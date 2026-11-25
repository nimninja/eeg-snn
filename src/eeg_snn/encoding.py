"""Delta-modulation spike encoder (send-on-delta), stateful so it can run on a live stream.

Each electrode emits a positive event when the signal rises ``threshold`` above a tracked
reference and a negative event when it falls ``threshold`` below it; the reference then
moves one step toward the signal. Output planes: 0 = positive (up), 1 = negative (down).
"""

from __future__ import annotations

import torch


def delta_encode_stateful(x: torch.Tensor, ref: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode x (B, C, T) given the carried reference ref (B, C). Returns spikes (B, T, 2, C) and the new ref."""
    B, C, T = x.shape
    out = torch.zeros(B, T, 2, C, dtype=x.dtype, device=x.device)
    for t in range(T):
        diff = x[:, :, t] - ref
        up = (diff >= threshold).to(x.dtype)
        down = (diff <= -threshold).to(x.dtype)
        out[:, t, 0] = up
        out[:, t, 1] = down
        ref = ref + threshold * (up - down)
    return out, ref


def delta_encode(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """One-shot encoding of independent windows x (B, C, T); the reference starts at each window's first sample."""
    spikes, _ = delta_encode_stateful(x, x[:, :, 0].clone(), threshold)
    return spikes
