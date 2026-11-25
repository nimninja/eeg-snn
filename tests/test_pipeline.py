"""Forward-only tests on synthetic data. Nothing here trains a model."""

import json

import numpy as np
import pytest
import torch

from eeg_snn.config import Config
from eeg_snn.data.chbmit import CHANNELS, FS, parse_summary, window_labels
from eeg_snn.data.dataset import CHBMITWindows, split_records
from eeg_snn.encoding import delta_encode, encode_batch
from eeg_snn.models import ARCHS, build_model

SUMMARY_NEW = """File Name: chb01_01.edf
File Start Time: 11:00:00
File End Time: 12:00:00
Number of Seizures in File: 0

File Name: chb01_03.edf
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds
"""

SUMMARY_OLD = """File Name: chb04_05.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 100 seconds
Seizure 1 End Time: 140 seconds
Seizure 2 Start Time: 500 seconds
Seizure 2 End Time: 520 seconds
"""


def test_parse_summary_both_formats():
    assert parse_summary(SUMMARY_NEW) == {"chb01_01.edf": [], "chb01_03.edf": [(2996.0, 3036.0)]}
    assert parse_summary(SUMMARY_OLD)["chb04_05.edf"] == [(100.0, 140.0), (500.0, 520.0)]


def test_window_labels_overlap_rule():
    starts, labels = window_labels(60 * FS, [(20.0, 30.0)], win_s=4.0, stride_s=2.0, min_overlap=0.5)
    sec = starts / FS
    # 18 s window covers 18-22 s: 2 of 4 s inside the seizure = 50%; 28 s window is symmetric at the end
    assert set(sec[labels == 1]) == {18.0, 20.0, 22.0, 24.0, 26.0, 28.0}
    assert labels[sec < 18].sum() == 0 and labels[sec > 28].sum() == 0


def _fake_cache(tmp_path, patient="chb99"):
    pdir = tmp_path / patient
    pdir.mkdir()
    recs = []
    for name, seiz in [("a", []), ("b", [(20.0, 30.0)]), ("c", []), ("d", [(10.0, 20.0)])]:
        n = 60 * FS
        np.save(pdir / f"{name}.npy", np.random.randn(len(CHANNELS), n).astype(np.float16))
        recs.append({"name": name, "n_samples": n, "seizures": seiz})
    meta = {"patient": patient, "fs": FS, "channels": CHANNELS, "records": recs}
    (pdir / "meta.json").write_text(json.dumps(meta))
    return meta


def test_split_never_shares_records(tmp_path):
    meta = _fake_cache(tmp_path)
    train, test = split_records(meta, test_seizure_idx=0, n_test_interictal=1)
    assert test[0] == "b" and set(train).isdisjoint(test)
    assert any(r["seizures"] for r in meta["records"] if r["name"] in train)  # train still sees a seizure


def test_dataset_items_and_subsampling(tmp_path):
    _fake_cache(tmp_path)
    full = CHBMITWindows(tmp_path, "chb99", ["a", "b"])
    x, y = full[0]
    assert x.shape == (len(CHANNELS), 4 * FS) and y.item() in (0, 1)
    assert abs(float(x.mean())) < 1e-3
    sub = CHBMITWindows(tmp_path, "chb99", ["a", "b"], interictal_ratio=2.0)
    assert (sub.labels == 0).sum() <= 2 * (sub.labels == 1).sum()


def test_delta_encode_tracks_a_ramp():
    t = torch.linspace(0, 4, 100)
    x = t.expand(1, 1, 100).clone()  # steady upward ramp, no downward movement
    s = delta_encode(x, threshold=0.5)
    assert s.shape == (1, 100, 2, 1)
    assert s[:, :, 0].sum() >= 7 and s[:, :, 1].sum() == 0


@pytest.mark.parametrize("encoding", ["delta", "rate"])
@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_forward_shapes(arch, encoding):
    cfg = Config(arch=arch, encoding=encoding, hidden=32, conv_channels=4, downsample=16)
    x = torch.randn(3, len(CHANNELS), 4 * FS)
    spikes = encode_batch(x, cfg)
    assert spikes.shape[0] == 3 and spikes.shape[3] == len(CHANNELS)
    model = build_model(cfg).eval()
    with torch.no_grad():
        logits = model(spikes)
    assert logits.shape == (3, 2)
    assert len(model.last_rates) >= 3 and all(0.0 <= r <= 1.0 for r in model.last_rates)
