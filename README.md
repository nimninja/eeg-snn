# NeuroMorph Experiment 1: SNN-triggered CNN for EEG seizure detection

Software proof of concept for a hybrid neuromorphic architecture on the
[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/): a tiny always-on spiking
neural network (the **sentinel**) watches the EEG stream and wakes a heavier 1D CNN only when it
sees something suspicious.

> **Research question.** Can a lightweight SNN continuously monitor EEG and selectively activate a
> more expensive CNN, substantially reducing computation while keeping detection performance?

Results, honest limitations and the research summary are in **[RESULTS.md](RESULTS.md)**. Generated
tables and 12+ figures are in [`results/exp1/`](results/exp1). This is an engineering proof of
concept on one patient with very few seizures; it is not evidence of clinical reliability.

Out of scope here: counterfactual verification, dynamic hardware reconfiguration, FPGA deployment,
analog circuit simulation, and any measured energy claim.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python -m pytest                     # 32 unit tests, synthetic data only
```

Python >= 3.10, PyTorch, snnTorch, MNE, NumPy, SciPy, pandas, scikit-learn, Matplotlib, PyYAML.
CPU, CUDA and Apple MPS are auto-detected (`device_cnn: auto`); the SNN runs on CPU by default
because its tiny sequential steps are faster there.

## Run the whole experiment (one command)

```bash
.venv/bin/python -m eeg_snn.run_experiment --config configs/exp1.yaml
```

This downloads chb01 if needed (about 1.6 GB, only the recordings in the configured ranges),
verifies it, preprocesses, runs sanity checks, trains the CNN and both SNNs, scores everything,
sweeps and freezes the sentinel threshold on validation, evaluates the three systems on test, and
writes figures, tables and checkpoints. Every stage caches its outputs, so a complete re-run from
cache takes under a minute. On an M-series Mac the two SNNs trained in about 5 minutes (in
parallel), the CNN in under a minute, and the chronological streaming replay took about 6 minutes.

Run or redo individual stages, or change settings without editing code:

```bash
python -m eeg_snn.run_experiment --stages train_snn_small,score,threshold,evaluate,plots,report
python -m eeg_snn.run_experiment --force score --set snns.small.hidden=[16] --set train_snn.epochs=10
```

Stages: `download verify preprocess sanity train_cnn train_snn[_<name>] score threshold evaluate plots report`.
Add or remove sentinel variants under `snns:` in [`configs/exp1.yaml`](configs/exp1.yaml); the
pipeline evaluates every entry.

## What is evaluated

| System | Behaviour |
|---|---|
| **A. Always-on CNN** | CNN on every 8 s window, decision every 2 s |
| **B. Always-on SNN** | SNN alone (score >= 0.5) |
| **C. Hybrid (NeuroMorph)** | SNN scores every decision; if score >= activation threshold the *same* CNN runs on the latest buffered window and decides; otherwise predict non-ictal |

Two sentinels are trained and compared: **SNN-small** (36-32-2, 34 neurons, 1,250 parameters) and
**SNN-large** (36-128-128-2, 258 neurons, 21,506 parameters). The CNN has 18,786 parameters and
15.6 M MACs per call.

### Data and splits

* chb01, chronological **recording-level** split: train 01-17 (4 seizures), validation 18-20
  (1 seizure), test 21-42 (2 seizures). Windows are generated inside each recording only, so there is
  no window-level leakage. chb01 contains no recordings numbered 28 or 35, so the test range holds
  20 recordings; recordings 43 and 46 lie outside the specified range and are unused. The verify
  stage logs such gaps and checks the 4 / 1 / 2 seizure counts.
* Preprocessing: 18 bipolar channels, 256 Hz, **causal** Butterworth band-pass 0.5-40 Hz
  (`sosfilt`, no look-ahead), per-channel z-score with statistics from **training recordings only**,
  clipping at 10 sigma. Windows are 8 s with 2 s stride (18 x 2048); a window is ictal when at
  least 50% of it lies inside an annotated seizure. All of this is configurable.
* Training samples every ictal window plus 10x freshly drawn interictal windows per epoch (balanced
  sampling), class-weighted loss, random start jitter of +/-0.5 s with exact label recomputation.
  Validation and test keep the true class distribution.

### SNN

Delta-modulation encoder (separate positive/negative events per electrode, stateful) ->
fully connected LIF layer(s) -> two output LIF neurons. Surrogate-gradient training with snnTorch
(fast-sigmoid surrogate), 2048 time steps per window, state reset per window. Seizure score =
`sigmoid(20 * (rate_ictal - rate_nonictal))` over the last 8 s of output spikes.

**Continuous causal mode:** `eeg_snn.inference.stream_snn` replays recordings chronologically in
2 s chunks with persistent neuron state and encoder reference, so every sample is processed exactly
once and no future sample is visible. It also counts spikes and synaptic operations (SOPs). On a
check of 40 validation windows its scores matched independent-window scores (Pearson r = 0.9999).

### Event-level metrics (identical for all systems)

A *decision* is timestamped at its window **end**. A seizure is **detected** if a positive decision
falls in `[onset, offset + 4 s]`; **latency** = first such decision time - onset. A positive decision
outside every such span is a false-positive decision; false positives less than 30 s apart merge
into one **false alarm**; **false alarms/hour** divides by interictal hours (decisions inside
seizure spans excluded). Definitions are in [`metrics.py`](src/eeg_snn/metrics.py) and unit-tested.

### Threshold selection (validation only, frozen before test)

The activation threshold is the one with the fewest CNN calls such that, on validation, the
hybrid keeps event sensitivity, keeps window-level sensitivity >= 95% of the CNN-only value, and
adds <= 4 s mean latency. The window-level and latency constraints exist because the validation set has
a **single** seizure, so event sensitivity alone is satisfied by an almost silent sentinel. The literal
event-only rule is still evaluated and reported. See RESULTS.md. The frozen thresholds were saved to
`results/exp1/threshold_frozen_before_test.json` before the test recordings were evaluated.

### Cost accounting

CNN cost is counted in **MACs**, SNN cost in **synaptic operations** (one per spike per outgoing
synapse). These are operation counts, **not energy**: a SOP (accumulate) and a MAC are different
hardware operations and are never converted. "CNN calls eliminated" is an inference-count reduction,
**not** a hardware duty cycle (wake-up latency, buffering and reconfiguration are not modelled).

## Layout

```
configs/exp1.yaml            all experiment settings
src/eeg_snn/
  config.py utils.py         typed YAML config, seeding, devices, logging
  data/                      download+verify, causal preprocessing, splits, windows, datasets
  encoding.py                stateful delta-modulation encoder
  models/                    SentinelSNN (snnTorch), SeizureCNN
  train.py inference.py      training; window + streaming scoring
  hybrid.py metrics.py       three systems, threshold sweep/selection, window+event metrics
  costs.py                   MAC / SOP accounting
  plots.py report.py         figures (PNG/SVG/PDF) and tables
  run_experiment.py          the single-command CLI
tests/test_pipeline.py       annotation parsing, splits, labelling, filtering, encoding, SNN state,
                             event metrics, hybrid logic, config
results/exp1/                checkpoints, scores, predictions, tables, figures, logs
```
