"""Experiment configuration. Every architecture experiment is one Config."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields


@dataclass
class Config:
    # data
    data_root: str = "data/chb-mit"      # raw PhysioNet download (patient folders inside)
    cache_dir: str = "cache"             # preprocessed .npy records
    patient: str = "chb01"
    win_s: float = 4.0                   # window length in seconds
    stride_s: float = 2.0                # window stride in seconds
    min_overlap: float = 0.5             # fraction of window inside a seizure to label it ictal
    interictal_ratio: float = 5.0        # train: keep this many interictal windows per ictal one
    test_seizure_idx: int = 0            # which seizure record to hold out for testing
    n_test_interictal_records: int = 2

    # encoding
    encoding: str = "delta"              # "delta" or "rate"
    downsample: int = 4                  # avg-pool factor before encoding (256 Hz -> 64 Hz)
    threshold: float = 0.5               # delta-modulation threshold (in z-score units)
    rate_gain: float = 1.0               # rate encoding: p = sigmoid(gain * x)

    # model
    arch: str = "fc"                     # "fc", "recurrent", "conv"
    hidden: int = 128
    n_layers: int = 2
    beta: float = 0.9
    learn_beta: bool = True
    conv_channels: int = 16

    # optimisation (used by train.py)
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    seed: int = 0
    device: str = "auto"                 # "auto" picks cuda, then mps, then cpu


def add_args(parser: argparse.ArgumentParser) -> None:
    defaults = Config()
    for f in fields(Config):
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in {"1", "true", "yes"}, default=default)
        else:
            parser.add_argument(f"--{f.name}", type=type(default), default=default)


def from_args(args: argparse.Namespace) -> Config:
    return Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
