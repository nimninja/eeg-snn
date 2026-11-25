"""Windowed access to the cached, causally filtered recordings.

``build_window_table`` produces one row per window with recording id, timestamps and
seizure overlap, so every prediction can be traced back to a time in a recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import Config
from .chbmit import overlap_fraction, window_overlap


class Normalizer:
    """Per-channel z-score using training-recording statistics, with outlier clipping."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, clip_sigma: float = 10.0):
        self.mean = mean.astype(np.float32)[:, None]
        self.std = std.astype(np.float32)[:, None]
        self.clip = clip_sigma

    @classmethod
    def from_cache(cls, root: Path, clip_sigma: float) -> "Normalizer":
        z = np.load(root / "norm.npz")
        return cls(z["mean"], z["std"], clip_sigma)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (x.astype(np.float32) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip) if self.clip else z


class RecordStore:
    """Lazy memory-mapped access to cached recordings."""

    def __init__(self, root: Path, meta: dict, normalizer: Normalizer):
        self.root, self.norm = root, normalizer
        self.fs = meta["fs"]
        self.meta = {r["name"]: r for r in meta["records"]}
        self._mm: dict[str, np.ndarray] = {}

    def raw(self, name: str) -> np.ndarray:
        if name not in self._mm:
            self._mm[name] = np.load(self.root / f"{name}.npy", mmap_mode="r")
        return self._mm[name]

    def window(self, name: str, start: int, win: int) -> np.ndarray:
        return self.norm(np.asarray(self.raw(name)[:, start : start + win]))

    def full(self, name: str) -> np.ndarray:
        """Entire normalised recording, (C, N) float32 (used for chronological replay)."""
        return self.norm(np.asarray(self.raw(name)))

    def seizures(self, name: str) -> list[tuple[float, float]]:
        return [tuple(s) for s in self.meta[name]["seizures"]]


def build_window_table(cfg: Config, meta: dict, names: list[str]) -> pd.DataFrame:
    """One row per window: record, start sample, t_start/t_end (s), seizure overlap fraction, label."""
    p = cfg.preprocess
    rows = []
    by_name = {r["name"]: r for r in meta["records"]}
    for name in names:
        rec = by_name[name]
        starts, frac = window_overlap(rec["n_samples"], [tuple(s) for s in rec["seizures"]], p.fs, p.win_s, p.stride_s)
        df = pd.DataFrame({"record": name, "start": starts})
        df["t_start"] = starts / p.fs
        df["t_end"] = df["t_start"] + p.win_s
        df["overlap_frac"] = frac
        df["label"] = (frac >= p.min_overlap - 1e-9).astype(int)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["record", "start", "t_start", "t_end", "overlap_frac", "label"])


class WindowDataset(Dataset):
    """Windows (C, win) float32 + 0/1 label. Optional random start jitter for training.

    With jitter the label is recomputed exactly from the seizure annotations at the shifted position.
    """

    def __init__(self, store: RecordStore, table: pd.DataFrame, cfg: Config, jitter_s: float = 0.0, seed: int = 0):
        self.store, self.table = store, table.reset_index(drop=True)
        self.win, self.min_overlap = cfg.win, cfg.preprocess.min_overlap
        self.jitter = int(round(jitter_s * cfg.preprocess.fs))
        self.rng = np.random.default_rng(seed)
        self._rec = self.table["record"].to_numpy()
        self._start = self.table["start"].to_numpy()
        self._label = self.table["label"].to_numpy()
        self._seiz = {n: [(a * store.fs, b * store.fs) for a, b in store.seizures(n)] for n in set(self._rec)}

    def __len__(self) -> int:
        return len(self.table)

    @property
    def labels(self) -> np.ndarray:
        return self._label

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        name, start, label = self._rec[i], int(self._start[i]), int(self._label[i])
        if self.jitter:
            n = self.store.meta[name]["n_samples"]
            start = int(np.clip(start + self.rng.integers(-self.jitter, self.jitter + 1), 0, n - self.win))
            label = int(overlap_fraction(start, self.win, self._seiz[name]) >= self.min_overlap - 1e-9)
        return torch.from_numpy(self.store.window(name, start, self.win)), torch.tensor(label, dtype=torch.long)


@dataclass
class Data:
    """Everything the experiment stages need: metadata, lazy record store and per-split window tables."""

    meta: dict
    store: RecordStore
    tables: dict[str, pd.DataFrame]


def load_data(cfg: Config) -> Data:
    from .preprocess import load_meta  # local import keeps module import order simple

    meta = load_meta(cfg)
    root = cfg.cache_root()
    store = RecordStore(root, meta, Normalizer.from_cache(root, cfg.preprocess.clip_sigma))
    tables = {split: build_window_table(cfg, meta, names) for split, names in meta["splits"].items()}
    return Data(meta=meta, store=store, tables=tables)


def epoch_indices(labels: np.ndarray, neg_per_pos: float, rng: np.random.Generator) -> np.ndarray:
    """All ictal windows plus ``neg_per_pos`` x as many freshly drawn interictal windows, shuffled."""
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    k = min(len(neg), int(round(neg_per_pos * max(len(pos), 1))))
    idx = np.concatenate([pos, rng.choice(neg, size=k, replace=False)])
    return rng.permutation(idx)
