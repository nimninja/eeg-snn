"""Operation counting. These are *operation counts*, not energy.

* CNN cost is counted in multiply-accumulates (MACs) of Conv1d/Linear layers; batch-norm,
  ReLU, pooling and dropout are ignored (a small fraction of the total).
* SNN cost is counted in synaptic operations (SOPs): one accumulate per spike per outgoing
  synapse. Membrane leak/update operations are reported separately as neuron updates.

A SOP (an accumulate) and a MAC are different hardware operations and are not equivalent in
energy or area. This module never converts between them.
"""

from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def count_macs(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    """MACs of one forward pass of a single example, via forward hooks on Conv1d / Linear."""
    total = 0
    hooks = []

    def conv_hook(m: nn.Conv1d, _inp, out):
        nonlocal total
        total += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0]

    def lin_hook(m: nn.Linear, _inp, out):
        nonlocal total
        total += out.numel() // out.shape[0] * m.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    p = next(model.parameters())
    model(torch.zeros(1, *input_shape, device=p.device, dtype=p.dtype))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(total)


def snn_neuron_updates(model, n_steps: int) -> int:
    """Membrane updates if every neuron is updated each time step (digital simulation; analog is continuous)."""
    return int(model.n_neurons() * n_steps)
