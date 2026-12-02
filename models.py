"""Two spiking models: input -> HIDDEN LIF neurons (64 by default) -> linear readout of their firing rates -> 2 scores."""
import snntorch as snn
import torch
from snntorch import surrogate
from torch import nn

BETA = 0.98                  # membrane decay per sample, fixed, both layers
THRESHOLD = 1.0
HIDDEN = 64                  # default hidden size; build_model(name, hidden) overrides it
DELTA_STEP_UV = 10.0         # delta encoder step, microvolts
DIRECT_WEIGHT_SCALE = 0.01   # direct model: input weights start 100x smaller because inputs are raw microvolts
RESCALED_DELTA_STEP = 0.30   # delta step when inputs are divided by the running amplitude: same mean spike rate as
                             # the 10 uV step on 4000 random normal training windows (1599 vs 1598 spikes/s)


def delta_encode(x, step=DELTA_STEP_UV):
    """(batch, time, 18) in microvolts -> (batch, time, 36): 18 'up' lines followed by 18 'down' lines.

    The reference starts at the window's first sample and moves one step per spike."""
    reference = x[:, 0].clone()
    spikes = []
    for t in range(x.shape[1]):
        difference = x[:, t] - reference
        up = (difference >= step).float()
        down = (difference <= -step).float()
        reference = reference + step * (up - down)
        spikes.append(torch.cat([up, down], dim=1))
    return torch.stack(spikes, dim=1)


class SNN(nn.Module):
    def __init__(self, n_inputs, hidden=HIDDEN):
        super().__init__()
        self.hidden = hidden
        self.fc1 = nn.Linear(n_inputs, hidden)
        self.lif1 = snn.Leaky(beta=BETA, threshold=THRESHOLD, spike_grad=surrogate.fast_sigmoid())
        self.fc2 = nn.Linear(hidden, 2)         # non-spiking readout

    def forward(self, x):
        """(batch, time, n_inputs) -> scores (batch, 2) as [no seizure, seizure]."""
        batch = x.shape[0]
        voltage1 = x.new_zeros(batch, self.hidden)   # voltages start at 0 for every window
        hidden_counts = x.new_zeros(batch, self.hidden)
        for t in range(x.shape[1]):             # one time step per EEG sample
            spikes1, voltage1 = self.lif1(self.fc1(x[:, t]), voltage1)
            hidden_counts = hidden_counts + spikes1
        rates = hidden_counts / x.shape[1]      # fraction of steps each hidden neuron fired
        return self.fc2(rates)


class DeltaSNN(SNN):
    def __init__(self, hidden=HIDDEN, rescaled=False):
        super().__init__(n_inputs=36, hidden=hidden)
        self.step = RESCALED_DELTA_STEP if rescaled else DELTA_STEP_UV

    def forward(self, x):
        return super().forward(delta_encode(x, self.step))


class DirectSNN(SNN):
    def __init__(self, hidden=HIDDEN, rescaled=False):
        super().__init__(n_inputs=18, hidden=hidden)
        if not rescaled:                        # rescaled inputs are already around 1, so default weights are kept
            with torch.no_grad():
                self.fc1.weight *= DIRECT_WEIGHT_SCALE


def build_model(name, hidden=HIDDEN, rescaled=False):
    return {"delta": DeltaSNN, "direct": DirectSNN}[name](hidden, rescaled)
