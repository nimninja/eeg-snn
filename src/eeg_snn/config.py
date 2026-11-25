"""Experiment configuration: typed defaults, YAML overrides, CLI ``--set`` overrides.

Everything about an experiment lives in one :class:`Config`. Unknown keys raise a
:class:`ConfigError` that lists the valid keys, so typos fail loudly.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for invalid or unknown configuration values."""


@dataclass
class DataCfg:
    root: str = "data/chb-mit"
    cache_dir: str = "cache"
    patient: str = "chb01"
    train_records: list[int] = field(default_factory=lambda: [1, 17])
    val_records: list[int] = field(default_factory=lambda: [18, 20])
    test_records: list[int] = field(default_factory=lambda: [21, 42])
    expected_seizures: dict[str, int] | None = field(default_factory=lambda: {"train": 4, "val": 1, "test": 2})
    base_url: str = "https://physionet.org/files/chbmit/1.0.0"


@dataclass
class PreprocCfg:
    fs: int = 256
    win_s: float = 8.0
    stride_s: float = 2.0
    min_overlap: float = 0.5
    band_hz: list[float] = field(default_factory=lambda: [0.5, 40.0])
    filter_order: int = 4
    clip_sigma: float = 10.0


@dataclass
class CNNCfg:
    channels: list[int] = field(default_factory=lambda: [32, 64])
    kernel: int = 7
    pool: int = 4
    dropout: float = 0.2


@dataclass
class SNNCfg:
    hidden: list[int] = field(default_factory=lambda: [32])
    beta: float = 0.9
    threshold: float = 1.0
    enc_threshold: float = 0.5
    learn_beta: bool = False
    logit_scale: float = 20.0
    rate_reg: float = 0.0
    bias: bool = True
    slope: float = 25.0  # fast-sigmoid surrogate-gradient slope


@dataclass
class TrainCfg:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    neg_per_pos: float = 10.0
    pos_weight: float = 2.0
    jitter_s: float = 0.5
    patience: int = 10
    select_metric: str = "loss"
    val_every: int = 1
    grad_clip: float = 5.0


@dataclass
class EvalCfg:
    cnn_threshold: float = 0.5
    snn_only_threshold: float = 0.5
    n_thresholds: int = 201
    required_event_sensitivity: float | None = None
    window_sensitivity_retention: float | None = 0.95  # hybrid val window sensitivity >= this x CNN-only val window sensitivity
    max_extra_latency_s: float | None = 4.0            # hybrid val mean latency <= CNN-only val latency + this
    event_tolerance_s: float = 4.0
    merge_gap_s: float = 30.0
    stream_batch: int = 32


@dataclass
class Config:
    seed: int = 0
    out_dir: str = "results/exp1"
    device_cnn: str = "auto"
    device_snn: str = "cpu"
    threads: int = 0  # torch CPU threads; 0 = library default
    data: DataCfg = field(default_factory=DataCfg)
    preprocess: PreprocCfg = field(default_factory=PreprocCfg)
    cnn: CNNCfg = field(default_factory=CNNCfg)
    snns: dict[str, SNNCfg] = field(default_factory=lambda: {"small": SNNCfg(hidden=[32]), "large": SNNCfg(hidden=[128, 128])})
    train_cnn: TrainCfg = field(default_factory=lambda: TrainCfg(epochs=40, lr=1e-3, val_every=1))
    train_snn: TrainCfg = field(default_factory=lambda: TrainCfg(epochs=30, lr=2e-3, pos_weight=3.0, val_every=2))
    eval: EvalCfg = field(default_factory=EvalCfg)

    # ---- derived paths -------------------------------------------------
    @property
    def out(self) -> Path:
        return Path(self.out_dir)

    @property
    def win(self) -> int:
        return int(round(self.preprocess.win_s * self.preprocess.fs))

    @property
    def stride(self) -> int:
        return int(round(self.preprocess.stride_s * self.preprocess.fs))

    @property
    def chunk(self) -> int:
        """Samples per decision interval; the SNN streams in chunks of this size."""
        return self.stride

    @property
    def win_chunks(self) -> int:
        if self.win % self.stride:
            raise ConfigError("win_s must be a multiple of stride_s for streaming inference")
        return self.win // self.stride

    def cache_root(self) -> Path:
        """Cache directory keyed by the preprocessing parameters that change cached bytes."""
        p = self.preprocess
        key = json.dumps({"fs": p.fs, "band": p.band_hz, "order": p.filter_order, "train": self.data.train_records}, sort_keys=True)
        return Path(self.data.cache_dir) / self.data.patient / hashlib.sha1(key.encode()).hexdigest()[:10]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _merge(obj: Any, values: dict[str, Any], path: str = "") -> None:
    for key, val in values.items():
        if not hasattr(obj, key):
            valid = ", ".join(f.name for f in dataclasses.fields(obj))
            raise ConfigError(f"Unknown config key '{path}{key}'. Valid keys here: {valid}")
        cur = getattr(obj, key)
        if dataclasses.is_dataclass(cur):
            if not isinstance(val, dict):
                raise ConfigError(f"'{path}{key}' must be a mapping, got {type(val).__name__}")
            _merge(cur, val, f"{path}{key}.")
        elif key == "snns":
            if not isinstance(val, dict):
                raise ConfigError("'snns' must be a mapping of name -> settings")
            for name, sd in val.items():
                sc = cur.get(name) or SNNCfg()
                _merge(sc, sd or {}, f"snns.{name}.")
                cur[name] = sc
        else:
            setattr(obj, key, val)


def _parse_override(item: str) -> dict[str, Any]:
    if "=" not in item:
        raise ConfigError(f"Override '{item}' must look like key.subkey=value")
    key, raw = item.split("=", 1)
    out: dict[str, Any] = {}
    node = out
    parts = key.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(raw)
    return out


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}")
        _merge(cfg, yaml.safe_load(p.read_text()) or {})
    for item in overrides or []:
        _merge(cfg, _parse_override(item))
    for name in ("train_records", "val_records", "test_records"):
        lo, hi = getattr(cfg.data, name)
        if lo > hi:
            raise ConfigError(f"data.{name} must be [first, last] with first <= last")
    return cfg
