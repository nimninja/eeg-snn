"""Download and verify the CHB-MIT files an experiment needs (no-op for files already present)."""

from __future__ import annotations

import logging
import time
import urllib.request
from pathlib import Path

from tqdm import tqdm

from ..config import Config
from .chbmit import parse_summary, record_number

EDF_MAGIC = b"0       "  # every EDF file starts with the version field "0" padded to 8 bytes


class DataError(RuntimeError):
    """Raised when required dataset files are missing or corrupt."""


def _wanted(cfg: Config) -> list[tuple[int, int]]:
    d = cfg.data
    return [tuple(d.train_records), tuple(d.val_records), tuple(d.test_records)]  # type: ignore[arg-type]


def _in_ranges(n: int, ranges: list[tuple[int, int]]) -> bool:
    return any(lo <= n <= hi for lo, hi in ranges)


def _fetch(url: str, dest: Path, retries: int = 3) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:  # follows redirects (PhysioNet -> S3)
                expected = int(r.headers.get("Content-Length") or 0)
                n = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
            if n == 0 or (expected and n != expected):
                raise OSError(f"incomplete download ({n} of {expected or '?'} bytes)")
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001 - retry on any network error
            if attempt == retries:
                raise DataError(f"failed to download {url}: {e}") from e
            time.sleep(2 * attempt)


def _valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if path.suffix == ".edf":
        with open(path, "rb") as f:
            return f.read(8) == EDF_MAGIC
    return True


def patient_dir(cfg: Config) -> Path:
    return Path(cfg.data.root) / cfg.data.patient


def download_patient(cfg: Config, logger: logging.Logger) -> list[str]:
    """Ensure the summary file and every in-range EDF exist locally. Returns the recording stems."""
    pdir = patient_dir(cfg)
    pdir.mkdir(parents=True, exist_ok=True)
    patient = cfg.data.patient
    summary_path = pdir / f"{patient}-summary.txt"
    if not _valid(summary_path):
        logger.info("downloading %s-summary.txt", patient)
        _fetch(f"{cfg.data.base_url}/{patient}/{patient}-summary.txt", summary_path)
    summary = parse_summary(summary_path.read_text())

    ranges = _wanted(cfg)
    names = [n for n in summary if _in_ranges(record_number(n), ranges)]
    todo = [n for n in names if not _valid(pdir / n)]
    logger.info("%d recordings in range, %d already present, %d to download", len(names), len(names) - len(todo), len(todo))
    for n in tqdm(todo, desc="download", unit="file"):
        _fetch(f"{cfg.data.base_url}/{patient}/{n}", pdir / n)
    return [n[:-4] for n in names]


def verify_dataset(cfg: Config, logger: logging.Logger) -> dict[str, dict]:
    """Check every in-range recording and its annotations exist; return {stem: {seizures, n_bytes}}."""
    pdir = patient_dir(cfg)
    summary_path = pdir / f"{cfg.data.patient}-summary.txt"
    if not _valid(summary_path):
        raise DataError(f"missing or empty annotation file: {summary_path}. Run the 'download' stage.")
    summary = parse_summary(summary_path.read_text())
    ranges = _wanted(cfg)
    info: dict[str, dict] = {}
    for name, seizures in summary.items():
        if not _in_ranges(record_number(name), ranges):
            continue
        edf = pdir / name
        if not _valid(edf):
            raise DataError(f"missing or corrupt recording: {edf}. Run the 'download' stage.")
        info[name[:-4]] = {"seizures": seizures, "n_bytes": edf.stat().st_size}
    # the summary may legitimately skip numbers (CHB-MIT has gaps); report them rather than guess
    for lo, hi in ranges:
        missing = [k for k in range(lo, hi + 1) if f"{cfg.data.patient}_{k:02d}" not in info]
        if missing:
            logger.warning("recording numbers %s in range %d-%d are not part of the dataset", missing, lo, hi)
    logger.info("verified %d recordings, %d annotated seizures", len(info), sum(len(v["seizures"]) for v in info.values()))
    return info
