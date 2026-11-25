# eeg-snn

Spiking neural networks (snnTorch) for seizure detection on the
[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/).

**Status:** pipeline scaffolded and unit-tested on synthetic data. No dataset downloaded, no model trained yet.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python -m pytest        # forward-only tests on synthetic data
```

## Task

Patient-specific seizure **detection**: classify each 4 s window (2 s stride) of an
18-channel bipolar montage at 256 Hz as ictal / non-ictal. Evaluation is
leave-one-seizure-record-out; splits are by record, never by window, to avoid leakage
from overlapping windows.

## Layout

| Path | Purpose |
|---|---|
| `src/eeg_snn/data/chbmit.py` | summary-file parser, EDF loading, window labelling, caching |
| `src/eeg_snn/data/dataset.py` | lazy windowed `Dataset`, leave-one-seizure-out split |
| `src/eeg_snn/encoding.py` | spike encoders: delta modulation (default), Bernoulli rate |
| `src/eeg_snn/models.py` | `fc`, `recurrent`, `conv` SNNs; add new ones to `ARCHS` |
| `src/eeg_snn/config.py` | one `Config` per experiment (all fields are CLI flags) |
| `src/eeg_snn/preprocess.py` | EDF -> cached float16 `.npy` |
| `src/eeg_snn/train.py` | training/eval loop (not yet run) |

## Getting the data (not done yet)

The full set is about 40 GB; one patient is roughly 1-3 GB. Download only what you need
into `data/chb-mit/`, e.g. for `chb01`:

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/chb-mit https://physionet.org/files/chbmit/1.0.0/chb01/
```

## Running (when ready)

```bash
python -m eeg_snn.preprocess --patient chb01
python -m eeg_snn.train --patient chb01 --arch fc
```

Models log per-layer firing rates at evaluation as an energy proxy for comparing architectures.
