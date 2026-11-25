"""SNN architectures for the architecture experiments.

All models take spikes (B, T, P, C) and return class logits (B, 2) equal to the
output layer's spike count over T steps. After each forward, ``last_rates`` holds
the mean firing rate of every spiking layer (useful as an energy proxy).

Register a new architecture by adding a class and an entry in ``ARCHS``.
"""

from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

from .config import Config
from .encoding import n_planes

N_CLASSES = 2
N_CHANNELS = 18


def _lif(cfg: Config) -> snn.Leaky:
    return snn.Leaky(beta=cfg.beta, learn_beta=cfg.learn_beta, spike_grad=surrogate.fast_sigmoid())


class FCSNN(nn.Module):
    """Stack of Linear -> LIF layers on flattened (P*C) input at each step."""

    def __init__(self, cfg: Config):
        super().__init__()
        in_f = n_planes(cfg.encoding) * N_CHANNELS
        dims = [in_f] + [cfg.hidden] * cfg.n_layers
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.lifs = nn.ModuleList(_lif(cfg) for _ in self.fcs)
        self.out_fc = nn.Linear(cfg.hidden, N_CLASSES)
        self.out_lif = _lif(cfg)
        self.last_rates: list[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[:2]
        x = x.reshape(B, T, -1)
        mems = [lif.init_leaky() for lif in self.lifs]
        out_mem = self.out_lif.init_leaky()
        out, sums = [], [0.0] * (len(self.lifs) + 1)
        for t in range(T):
            h = x[:, t]
            for i, (fc, lif) in enumerate(zip(self.fcs, self.lifs)):
                h, mems[i] = lif(fc(h), mems[i])
                sums[i] = sums[i] + h.detach().mean()
            spk, out_mem = self.out_lif(self.out_fc(h), out_mem)
            sums[-1] = sums[-1] + spk.detach().mean()
            out.append(spk)
        self.last_rates = [float(s) / T for s in sums]
        return torch.stack(out).sum(0)


class RecurrentSNN(nn.Module):
    """Linear -> RLeaky (all-to-all recurrent LIF) layers; recurrence gives longer temporal memory."""

    def __init__(self, cfg: Config):
        super().__init__()
        in_f = n_planes(cfg.encoding) * N_CHANNELS
        dims = [in_f] + [cfg.hidden] * cfg.n_layers
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.lifs = nn.ModuleList(
            snn.RLeaky(
                beta=cfg.beta, learn_beta=cfg.learn_beta, linear_features=cfg.hidden,
                spike_grad=surrogate.fast_sigmoid(),
            )
            for _ in self.fcs
        )
        self.out_fc = nn.Linear(cfg.hidden, N_CLASSES)
        self.out_lif = _lif(cfg)
        self.last_rates: list[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[:2]
        x = x.reshape(B, T, -1)
        states = [lif.init_rleaky() for lif in self.lifs]  # (spk, mem) pairs
        out_mem = self.out_lif.init_leaky()
        out, sums = [], [0.0] * (len(self.lifs) + 1)
        for t in range(T):
            h = x[:, t]
            for i, (fc, lif) in enumerate(zip(self.fcs, self.lifs)):
                spk, mem = states[i]
                h, mem = lif(fc(h), spk, mem)
                states[i] = (h, mem)
                sums[i] = sums[i] + h.detach().mean()
            spk, out_mem = self.out_lif(self.out_fc(h), out_mem)
            sums[-1] = sums[-1] + spk.detach().mean()
            out.append(spk)
        self.last_rates = [float(s) / T for s in sums]
        return torch.stack(out).sum(0)


class ConvSNN(nn.Module):
    """Conv1d over the electrode axis at each step -> LIF, so spatial structure is shared across channels."""

    def __init__(self, cfg: Config):
        super().__init__()
        P, ch = n_planes(cfg.encoding), cfg.conv_channels
        self.conv1 = nn.Conv1d(P, ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.lif1, self.lif2 = _lif(cfg), _lif(cfg)
        self.fc = nn.Linear(ch * N_CHANNELS, cfg.hidden)
        self.lif3 = _lif(cfg)
        self.out_fc = nn.Linear(cfg.hidden, N_CLASSES)
        self.out_lif = _lif(cfg)
        self.last_rates: list[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[:2]  # x: (B, T, P, C)
        m1, m2, m3, mo = (l.init_leaky() for l in (self.lif1, self.lif2, self.lif3, self.out_lif))
        out, sums = [], [0.0] * 4
        for t in range(T):
            h, m1 = self.lif1(self.conv1(x[:, t]), m1)
            sums[0] = sums[0] + h.detach().mean()
            h, m2 = self.lif2(self.conv2(h), m2)
            sums[1] = sums[1] + h.detach().mean()
            h, m3 = self.lif3(self.fc(h.flatten(1)), m3)
            sums[2] = sums[2] + h.detach().mean()
            spk, mo = self.out_lif(self.out_fc(h), mo)
            sums[3] = sums[3] + spk.detach().mean()
            out.append(spk)
        self.last_rates = [float(s) / T for s in sums]
        return torch.stack(out).sum(0)


ARCHS: dict[str, type[nn.Module]] = {"fc": FCSNN, "recurrent": RecurrentSNN, "conv": ConvSNN}


def build_model(cfg: Config) -> nn.Module:
    if cfg.arch not in ARCHS:
        raise ValueError(f"unknown arch {cfg.arch!r}; choose from {sorted(ARCHS)}")
    return ARCHS[cfg.arch](cfg)
