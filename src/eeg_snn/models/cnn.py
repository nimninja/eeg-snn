"""Lightweight 1D CNN confirmation classifier: 18 x 2048 -> {non-ictal, ictal}."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import CNNCfg
from ..data.chbmit import N_CHANNELS


class SeizureCNN(nn.Module):
    """Conv1D(32) -> BN -> ReLU -> pool -> Conv1D(64) -> BN -> ReLU -> pool -> global average pool -> FC(2)."""

    def __init__(self, cfg: CNNCfg, n_channels: int = N_CHANNELS):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = n_channels
        for c_out in cfg.channels:
            layers += [
                nn.Conv1d(c_in, c_out, cfg.kernel, padding=cfg.kernel // 2),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(cfg.pool),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(c_in, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, C, T) -> logits (B, 2)."""
        h = self.features(x).mean(dim=-1)
        return self.fc(self.drop(h))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
