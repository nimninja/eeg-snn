"""Spike encoders. All return spikes shaped (B, T, P, C).

B batch, T time steps, P polarity/feature planes, C electrodes. Models flatten
or convolve over (P, C) as they need.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config


def delta_encode(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Delta modulation: spike when the signal moves ``threshold`` away from a tracked reference.

    x: (B, C, T) z-scored. Returns (B, T, 2, C) with plane 0 = up spikes, plane 1 = down spikes.
    Sparse and event-driven, which suits SNN hardware better than dense rate codes.
    """
    B, C, T = x.shape
    ref = x[:, :, 0].clone()
    out = torch.zeros(B, T, 2, C, device=x.device, dtype=x.dtype)
    for t in range(1, T):
        diff = x[:, :, t] - ref
        up = (diff >= threshold).to(x.dtype)
        down = (diff <= -threshold).to(x.dtype)
        out[:, t, 0] = up
        out[:, t, 1] = down
        ref = ref + threshold * (up - down)
    return out


def rate_encode(x: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Bernoulli rate coding of amplitude: p = sigmoid(gain * x) at every step.

    x: (B, C, T). Returns (B, T, 1, C).
    """
    p = torch.sigmoid(gain * x).permute(0, 2, 1).unsqueeze(2)
    return torch.bernoulli(p)


def encode_batch(x: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Raw z-scored windows (B, C, N) -> spikes (B, T, P, C)."""
    if cfg.downsample > 1:
        x = F.avg_pool1d(x, cfg.downsample)
    if cfg.encoding == "delta":
        return delta_encode(x, cfg.threshold)
    if cfg.encoding == "rate":
        return rate_encode(x, cfg.rate_gain)
    raise ValueError(f"unknown encoding {cfg.encoding!r}")


def n_planes(encoding: str) -> int:
    return {"delta": 2, "rate": 1}[encoding]
