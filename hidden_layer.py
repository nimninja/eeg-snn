import matplotlib.pyplot as plt
import snntorch as snn
import torch

weights = torch.nn.Linear(18, 16)  # 18 EEG channels -> 16 neurons
neurons = snn.Leaky(beta=0.9)      # spiking neurons, keep 90% of voltage each step

x = torch.rand(18)                 # fake EEG, held constant
voltage = torch.zeros(16)
voltages, outputs = [], []         # history for the plots

with torch.no_grad():              # just running, not training
    for step in range(50):
        spikes, voltage = neurons(weights(x), voltage)
        voltages.append(voltage)
        outputs.append(spikes)
        print(spikes.int().tolist())   # 16 values, each 0 or 1

voltages = torch.stack(voltages)   # 50 steps x 16 neurons
outputs = torch.stack(outputs)
steps = torch.arange(1, 51)

fig, axes = plt.subplots(4, 4, figsize=(12, 8), sharex=True, sharey=True, layout="constrained")
for i, ax in enumerate(axes.flat):
    fired = outputs[:, i] == 1
    ax.plot(steps, voltages[:, i], color="#2a78d6", linewidth=2, label="voltage")
    ax.axhline(neurons.threshold.item(), color="gray", linestyle="--", linewidth=1, label="threshold")
    ax.plot(steps[fired], voltages[fired, i], "o", color="#eb6834", label="spike")
    ax.set_title(f"neuron {i + 1}", fontsize=10)

fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside right upper")
fig.suptitle("Membrane voltage of the 16 neurons")
fig.supxlabel("time step")
fig.supylabel("voltage")
plt.show()
