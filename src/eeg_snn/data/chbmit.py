"""CHB-MIT parsing helpers: seizure annotations, EDF loading, window labelling.

CHB-MIT layout (PhysioNet): ``<root>/chb01/chb01_03.edf`` plus ``chb01-summary.txt``
listing seizure start/end seconds per file. Recordings are 256 Hz bipolar montages.
We use a fixed 18-channel subset present in (almost) every recording.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]
N_CHANNELS = len(CHANNELS)

_FILE_RE = re.compile(r"File Name:\s*(\S+\.edf)", re.I)
_START_RE = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", re.I)
_END_RE = re.compile(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", re.I)
_NUM_RE = re.compile(r"_(\d+)(?:\+\d+)?(?:\.edf)?$", re.I)


def record_number(name: str) -> int:
    """'chb01_21.edf' or 'chb01_21' -> 21."""
    m = _NUM_RE.search(name)
    if not m:
        raise ValueError(f"cannot parse recording number from {name!r}")
    return int(m.group(1))


def parse_summary(text: str) -> dict[str, list[tuple[float, float]]]:
    """Map edf file name -> list of (start_s, end_s) seizure intervals.

    Handles both summary formats ("Seizure Start Time" and "Seizure 1 Start Time").
    Files without seizures map to an empty list. Raises if a start has no matching end.
    """
    out: dict[str, list[tuple[float, float]]] = {}
    current: str | None = None
    pending: float | None = None
    for line in text.splitlines():
        m = _FILE_RE.search(line)
        if m:
            if pending is not None:
                raise ValueError(f"seizure start without end in {current}")
            current = m.group(1)
            out[current] = []
            continue
        if current is None:
            continue
        m = _START_RE.search(line)
        if m:
            pending = float(m.group(1))
            continue
        m = _END_RE.search(line)
        if m:
            if pending is None:
                raise ValueError(f"seizure end without start in {current}")
            out[current].append((pending, float(m.group(1))))
            pending = None
    if pending is not None:
        raise ValueError(f"seizure start without end in {current}")
    return out


def window_overlap(
    n_samples: int, seizures: list[tuple[float, float]], fs: int, win_s: float, stride_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Window start samples and the fraction of each window covered by a seizure.

    Windows are generated independently inside one recording (never across files).
    """
    win, stride = int(round(win_s * fs)), int(round(stride_s * fs))
    starts = np.arange(0, n_samples - win + 1, stride, dtype=np.int64)
    frac = np.zeros(len(starts))
    for s_start, s_end in seizures:
        a, b = s_start * fs, s_end * fs
        frac += np.clip(np.minimum(starts + win, b) - np.maximum(starts, a), 0, None) / win
    return starts, np.clip(frac, 0.0, 1.0)


def window_labels(
    n_samples: int,
    seizures: list[tuple[float, float]],
    fs: int = 256,
    win_s: float = 8.0,
    stride_s: float = 2.0,
    min_overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Window start samples and 0/1 labels: ictal when >= ``min_overlap`` of the window is seizure."""
    starts, frac = window_overlap(n_samples, seizures, fs, win_s, stride_s)
    return starts, (frac >= min_overlap - 1e-9).astype(np.int64)


def overlap_fraction(start: int, win: int, seizures_samples: list[tuple[float, float]]) -> float:
    """Fraction of ``[start, start+win)`` covered by seizures given in samples."""
    tot = 0.0
    for a, b in seizures_samples:
        tot += max(0.0, min(start + win, b) - max(start, a))
    return min(tot / win, 1.0)


def load_edf(path: Path, channels: list[str] = CHANNELS) -> tuple[np.ndarray, float] | None:
    """Read an EDF; return ((C, N) float32 microvolts in the fixed montage, fs) or None if channels are missing."""
    import mne  # imported lazily so unit tests that do not touch EDFs stay light

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    names = {n.upper(): n for n in raw.ch_names}
    picked = []
    for ch in channels:
        # some files carry duplicated channels such as "T8-P8-0" / "T8-P8-1"
        key = ch if ch in names else f"{ch}-0" if f"{ch}-0" in names else None
        if key is None:
            return None
        picked.append(names[key])
    data = raw.get_data(picks=picked) * 1e6  # volts -> microvolts
    return data.astype(np.float32), float(raw.info["sfreq"])
