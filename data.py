"""Raw CHB-MIT windows. By default no preprocessing: samples are only converted to the file's own unit (microvolts).

Optional causal rescale (Windows(split, rescale=True)): each channel of a window is divided by that channel's running
amplitude, exp(exponential moving average of log channel std) over the EARLIER windows of the same recording
(time constant SCALE_TAU_MIN). The first SCALE_MIN_HIST windows of every recording only build the average and are
left out of the dataset."""
import csv
import re
from pathlib import Path

import numpy as np
import torch

DATA = Path("data/chb-mit")
CHANNELS = ("FP1-F7 F7-T7 T7-P7 P7-O1 FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 C4-P4 P4-O2 "
            "FP2-F8 F8-T8 T8-P8 P8-O2 FZ-CZ CZ-PZ").split()
FS = 256
WIN_S = 4
WIN = WIN_S * FS                      # 1024 samples
SCALE_TAU_MIN = 10                    # running-amplitude time constant, minutes
SCALE_MIN_HIST = 15                   # windows (1 min) needed before a window gets a running amplitude
CACHE = Path("cache")


def read_header(path):
    """Where the 18 channels sit inside an EDF file and how to turn its integers into microvolts."""
    with open(path, "rb") as f:
        head = f.read(256)
        n_signals = int(head[252:256])
        signals = f.read(256 * n_signals)

    def column(offset, width):        # EDF stores each header field for all signals in turn
        start = offset * n_signals
        return [signals[start + i * width:start + (i + 1) * width].decode("latin-1").strip()
                for i in range(n_signals)]

    labels = [name.upper() for name in column(0, 16)]
    units = column(96, 8)
    phys_min, phys_max = column(104, 8), column(112, 8)
    dig_min, dig_max = column(120, 8), column(128, 8)
    per_record = [int(v) for v in column(216, 8)]
    picks = [labels.index(c) for c in CHANNELS]            # first copy of a duplicated label
    assert float(head[244:252]) == 1.0 and all(per_record[i] == FS and units[i] == "uV" for i in picks), path

    gain = np.array([(float(phys_max[i]) - float(phys_min[i])) / (float(dig_max[i]) - float(dig_min[i]))
                     for i in picks], dtype=np.float32)
    zero = np.array([float(phys_min[i]) - float(dig_min[i]) * g for i, g in zip(picks, gain)], dtype=np.float32)
    starts = np.cumsum([0] + per_record)
    return {"data_start": int(head[184:192]), "n_records": int(head[236:244]),
            "record_len": int(starts[-1]), "columns": [slice(starts[i], starts[i] + FS) for i in picks],
            "gain": gain, "zero": zero}


def read_window(path, header, start):
    """(1024, 18) microvolts, beginning at sample `start` (a whole second)."""
    length = header["record_len"]
    raw = np.fromfile(path, dtype="<i2", count=WIN_S * length,
                      offset=header["data_start"] + 2 * length * (start // FS)).reshape(WIN_S, length)
    digital = np.stack([raw[:, columns].reshape(-1) for columns in header["columns"]], axis=1)
    return digital.astype(np.float32) * header["gain"] + header["zero"]


def seizure_times(patient):
    """{recording name: [(start_s, end_s), ...]} from the patient's summary file."""
    text = (DATA / patient / f"{patient}-summary.txt").read_text(errors="replace")
    found = {}
    for block in text.split("File Name:")[1:]:
        starts = re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", block)
        found[block.split()[0]] = [(int(a), int(b)) for a, b in zip(starts, ends)]
    return found


def read_recording(path, header):
    """All whole 4 s windows of a recording: (n_windows, 1024, 18) microvolts."""
    n = header["n_records"] // WIN_S
    raw = np.fromfile(path, dtype="<i2", count=n * WIN_S * header["record_len"],
                      offset=header["data_start"]).reshape(n * WIN_S, header["record_len"])
    digital = np.stack([raw[:, columns].reshape(-1) for columns in header["columns"]], axis=1)
    return (digital.astype(np.float32) * header["gain"] + header["zero"]).reshape(n, WIN, len(CHANNELS))


def running_amplitude(stds, positions):
    """Per window and channel: exp(EMA of log std) over the earlier windows of its recording; NaN for the first
    SCALE_MIN_HIST windows. The EMA starts at the mean over those first windows."""
    a = 1 - np.exp(-WIN_S / (SCALE_TAU_MIN * 60))
    log_std = np.log(np.maximum(stds.astype(np.float64), 1e-3))
    out = np.full(log_std.shape, np.nan)
    starts = np.flatnonzero(positions == 0)
    for lo, hi in zip(starts, list(starts[1:]) + [len(positions)]):
        if hi - lo <= SCALE_MIN_HIST:
            continue
        ema = log_std[lo:lo + SCALE_MIN_HIST].mean(0)
        for k in range(lo + SCALE_MIN_HIST, hi):
            out[k] = ema                                    # uses windows before k only
            ema = ema + a * (log_std[k] - ema)
    return np.exp(out).astype(np.float32)


class Windows(torch.utils.data.Dataset):
    """All non-overlapping 4 s windows of one split. Label 1 if at least half the window is seizure."""

    def __init__(self, split, rescale=False):
        self.files, self.headers, index, labels, subjects = [], [], [], [], []
        times = {}
        with open("split.csv") as f:
            rows = [row for row in csv.DictReader(f) if row["split"] == split]
        for row in rows:
            path, patient = DATA / row["file"], row["patient"]
            header = read_header(path)
            times.setdefault(patient, seizure_times(patient))
            seizures = times[patient].get(path.name, [])
            for k in range(header["n_records"] // WIN_S):   # a leftover piece under 4 s is dropped
                t0, t1 = k * WIN_S, (k + 1) * WIN_S
                inside = sum(max(0, min(t1, end) - max(t0, start)) for start, end in seizures)
                index.append((len(self.files), k * WIN))
                labels.append(int(inside >= WIN_S / 2))
                subjects.append(row["subject"])
            self.files.append(path)
            self.headers.append(header)
        self.index = np.array(index)
        self.labels = np.array(labels, dtype=np.int64)
        self.subjects = np.array(subjects)
        self.scale = None
        if rescale:
            scale = running_amplitude(self.window_stds(split), self.index[:, 1] // WIN)
            keep = self.index[:, 1] // WIN >= SCALE_MIN_HIST
            self.index, self.labels, self.subjects = self.index[keep], self.labels[keep], self.subjects[keep]
            self.scale = scale[keep]

    def window_stds(self, split):
        """Std of every window and channel (microvolts, window mean removed), cached in cache/."""
        path = CACHE / f"window_stds_{split}.npy"
        if path.exists():
            stds = np.load(path)
        else:
            stds = np.concatenate([read_recording(f, h).std(1) for f, h in zip(self.files, self.headers)])
            CACHE.mkdir(exist_ok=True)
            np.save(path, stds)
        assert len(stds) == len(self.index)
        return stds

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        file, start = self.index[i]
        x = read_window(self.files[file], self.headers[file], int(start))
        if self.scale is not None:
            x = x / self.scale[i]
        return torch.from_numpy(x), int(self.labels[i])
