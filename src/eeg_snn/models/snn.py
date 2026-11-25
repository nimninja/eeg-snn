"""Lightweight spiking sentinel: delta-encoded EEG -> LIF hidden layer(s) -> 2 output LIF neurons.

The network is processed one time step at a time. ``forward`` handles independent windows
(state reset per window, used for surrogate-gradient training); ``step`` + an explicit state
supports continuous causal inference where neuron state persists across the live stream.

Seizure score = sigmoid(logit_scale * (rate_ictal - rate_nonictal)), where rate is the output
neuron's spike count per time step over the last ``win`` samples. That is a monotone function of
a difference of two spike counters, which is cheap to read out in hardware.
"""

from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

from ..config import SNNCfg
from ..data.chbmit import N_CHANNELS


class SentinelSNN(nn.Module):
    def __init__(self, cfg: SNNCfg, n_channels: int = N_CHANNELS):
        super().__init__()
        self.cfg = cfg
        self.in_features = 2 * n_channels  # positive + negative delta events per electrode
        self.sizes = [self.in_features, *cfg.hidden, 2]
        sg = surrogate.fast_sigmoid(slope=cfg.slope)

        def lif() -> snn.Leaky:
            return snn.Leaky(beta=cfg.beta, threshold=cfg.threshold, spike_grad=sg, learn_beta=cfg.learn_beta, reset_mechanism="subtract")

        self.fcs = nn.ModuleList(nn.Linear(a, b, bias=cfg.bias) for a, b in zip(self.sizes[:-2], self.sizes[1:-1]))
        self.lifs = nn.ModuleList(lif() for _ in self.fcs)
        self.out_fc = nn.Linear(self.sizes[-2], 2, bias=cfg.bias)
        self.out_lif = lif()

    # ---- state ---------------------------------------------------------
    def init_state(self, batch: int, device: torch.device | str = "cpu") -> list[torch.Tensor]:
        """Zero membrane potentials: one tensor per hidden layer plus the output layer."""
        return [torch.zeros(batch, n, device=device) for n in self.sizes[1:]]

    def step(self, x_t: torch.Tensor, mems: list[torch.Tensor]):
        """One time step. x_t (B, 2C) spikes. Returns (output spikes (B, 2), hidden spikes list, new mems)."""
        h, new, hidden = x_t, [], []
        for fc, lif, mem in zip(self.fcs, self.lifs, mems[:-1]):
            h, mem = lif(fc(h), mem)
            new.append(mem)
            hidden.append(h)
        out, omem = self.out_lif(self.out_fc(h), mems[-1])
        new.append(omem)
        return out, hidden, new

    # ---- independent windows -------------------------------------------
    def forward(self, spikes: torch.Tensor, record: bool = False):
        """spikes (B, T, P, C) -> (logits (B, 2), aux). State is reset for every call.

        aux: out_counts (B, 2); hidden_counts list of (B,) total spikes per layer;
        in_events (B,); rate_penalty scalar (mean hidden firing rate, differentiable);
        trace (only if record) dict of per-step spike tensors.
        """
        B, T = spikes.shape[:2]
        x = spikes.reshape(B, T, -1)
        mems = self.init_state(B, x.device)
        out_counts = torch.zeros(B, 2, device=x.device)
        hid_counts = [torch.zeros(B, device=x.device) for _ in self.fcs]
        trace_out, trace_hid = [], [[] for _ in self.fcs]
        for t in range(T):
            out, hidden, mems = self.step(x[:, t], mems)
            out_counts = out_counts + out
            for l, h in enumerate(hidden):
                hid_counts[l] = hid_counts[l] + h.sum(1)
                if record:
                    trace_hid[l].append(h.detach())
            if record:
                trace_out.append(out.detach())
        logits = self.cfg.logit_scale * out_counts / T
        rate_pen = sum((c / (T * n)).mean() for c, n in zip(hid_counts, self.sizes[1:-1])) if hid_counts else logits.new_zeros(())
        aux = {
            "out_counts": out_counts.detach(),
            "hidden_counts": [c.detach() for c in hid_counts],
            "in_events": x.detach().sum((1, 2)),
            "rate_penalty": rate_pen,
        }
        if record:
            aux["trace"] = {"out": torch.stack(trace_out, 1), "hidden": [torch.stack(h, 1) for h in trace_hid], "input": x.detach()}
        return logits, aux

    # ---- hardware-facing accounting ------------------------------------
    def synaptic_ops(self, in_events: torch.Tensor, hidden_counts: list[torch.Tensor]) -> torch.Tensor:
        """Synaptic operations: every spike triggers one accumulate per outgoing synapse."""
        total = in_events * self.sizes[1]
        for l, c in enumerate(hidden_counts):
            total = total + c * self.sizes[l + 2]
        return total

    def n_synapses(self) -> int:
        return sum(a * b for a, b in zip(self.sizes[:-1], self.sizes[1:]))

    def n_neurons(self) -> int:
        return sum(self.sizes[1:])

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
