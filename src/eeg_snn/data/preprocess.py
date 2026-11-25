"""Causal preprocessing and caching.

Each recording is read, restricted to the fixed 18-channel montage, band-passed with a
*causal* Butterworth filter (``sosfilt``: output at time t depends only on samples <= t,
as a wearable would compute it) and cached as float16 microvolts. Normalisation
statistics are computed from the training recordings only.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy import signal
from tqdm import tqdm

from ..config import Config
from ..utils import load_json, save_json
from .chbmit import CHANNELS, load_edf, parse_summary, record_number
from .download import DataError, patient_dir
from .splits import assert_disjoint, split_records


def causal_bandpass(x: np.ndarray, fs: float, band_hz: list[float], order: int) -> np.ndarray:
    """Causal Butterworth band-pass on (C, N). Filter state starts at the DC steady state of x[:, 0]."""
    sos = signal.butter(order, band_hz, btype="bandpass", fs=fs, output="sos")
    zi = signal.sosfilt_zi(sos)[:, None, :] * x[None, :, :1].astype(np.float64)
    y, _ = signal.sosfilt(sos, x.astype(np.float64), axis=-1, zi=zi)
    return y.astype(np.float32)


def fit_normalizer(root: Path, train_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over the given (training) cached recordings only, float64 accumulation."""
    n = 0
    s1 = s2 = 0.0
    for name in train_names:
        a = np.load(root / f"{name}.npy").astype(np.float64)
        s1 = s1 + a.sum(axis=1)
        s2 = s2 + (a**2).sum(axis=1)
        n += a.shape[1]
    mean = s1 / n
    return mean, np.sqrt(np.maximum(s2 / n - mean**2, 1e-12))


def splits_from_config(cfg: Config, names: list[str]) -> dict[str, list[str]]:
    d = cfg.data
    splits = split_records(names, {"train": tuple(d.train_records), "val": tuple(d.val_records), "test": tuple(d.test_records)})
    assert_disjoint(splits)
    return splits


def preprocess_patient(cfg: Config, logger: logging.Logger, force: bool = False) -> Path:
    """Filter + cache all in-range recordings and fit train-only normalisation. Returns the cache dir."""
    root = cfg.cache_root()
    meta_path = root / "meta.json"
    if meta_path.exists() and not force:
        logger.info("preprocessing cache found: %s", root)
        return root
    root.mkdir(parents=True, exist_ok=True)

    pdir = patient_dir(cfg)
    summary = parse_summary((pdir / f"{cfg.data.patient}-summary.txt").read_text())
    stems = [n[:-4] for n in summary]
    splits = splits_from_config(cfg, stems)
    in_split = {s: sp for sp, names in splits.items() for s in names}

    p = cfg.preprocess
    records = []
    for stem in tqdm(sorted(in_split, key=record_number), desc="preprocess", unit="rec"):
        edf = pdir / f"{stem}.edf"
        if not edf.exists():
            raise DataError(f"recording {edf} is missing; run the 'download' stage")
        loaded = load_edf(edf)
        if loaded is None:
            raise DataError(f"{edf.name} lacks one of the required channels {CHANNELS}")
        x, fs = loaded
        if int(round(fs)) != p.fs:
            raise DataError(f"{edf.name} has fs={fs}, expected {p.fs}")
        y = causal_bandpass(x, fs, p.band_hz, p.filter_order)
        np.save(root / f"{stem}.npy", y.astype(np.float16))
        records.append({"name": stem, "split": in_split[stem], "n_samples": int(y.shape[1]), "seizures": summary[f"{stem}.edf"]})

    train_names = [r["name"] for r in records if r["split"] == "train"]
    mean, std = fit_normalizer(root, train_names)
    np.savez(root / "norm.npz", mean=mean, std=std, fit_on=np.array(train_names))

    save_json(
        {
            "patient": cfg.data.patient,
            "fs": p.fs,
            "channels": CHANNELS,
            "band_hz": p.band_hz,
            "filter_order": p.filter_order,
            "causal": True,
            "splits": splits,
            "records": records,
        },
        meta_path,
    )
    logger.info("cached %d recordings to %s", len(records), root)
    return root


def load_meta(cfg: Config) -> dict:
    path = cfg.cache_root() / "meta.json"
    if not path.exists():
        raise DataError(f"no preprocessing cache at {path}; run the 'preprocess' stage")
    return load_json(path)
