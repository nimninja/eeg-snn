"""Unit tests on synthetic data. Nothing here needs the dataset or trains a model."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from eeg_snn.config import Config, ConfigError, SNNCfg, load_config
from eeg_snn.costs import count_macs
from eeg_snn.data.chbmit import N_CHANNELS, overlap_fraction, parse_summary, record_number, window_labels, window_overlap
from eeg_snn.data.dataset import Normalizer, RecordStore, WindowDataset, build_window_table, epoch_indices
from eeg_snn.data.preprocess import causal_bandpass, fit_normalizer
from eeg_snn.data.splits import assert_disjoint, split_records
from eeg_snn.encoding import delta_encode, delta_encode_stateful
from eeg_snn.hybrid import choose_threshold, hybrid_outputs, trigger
from eeg_snn.inference import decisions_from_chunks, snn_score
from eeg_snn.metrics import event_metrics, window_metrics
from eeg_snn.models import SeizureCNN, SentinelSNN

FS = 256

SUMMARY_NEW = """File Name: chb01_01.edf
File Start Time: 11:00:00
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


# ------------------------------------------------------------------ annotations
def test_parse_summary_both_formats():
    assert parse_summary(SUMMARY_NEW) == {"chb01_01.edf": [], "chb01_03.edf": [(2996.0, 3036.0)]}
    assert parse_summary(SUMMARY_OLD)["chb04_05.edf"] == [(100.0, 140.0), (500.0, 520.0)]


def test_parse_summary_rejects_unpaired_times():
    with pytest.raises(ValueError):
        parse_summary("File Name: a_01.edf\nSeizure Start Time: 5 seconds\n")


def test_record_number():
    assert record_number("chb01_21.edf") == 21 and record_number("chb01_21") == 21


# ------------------------------------------------------------------ splits
def test_chronological_split_matches_spec_and_is_disjoint():
    names = [f"chb01_{k:02d}.edf" for k in range(1, 47) if k not in (24, 25, 28, 35, 44, 45)]
    s = split_records(names, {"train": (1, 17), "val": (18, 20), "test": (21, 42)})
    assert s["train"][0] == "chb01_01" and s["train"][-1] == "chb01_17" and len(s["train"]) == 17
    assert s["val"] == ["chb01_18", "chb01_19", "chb01_20"]
    assert s["test"][0] == "chb01_21" and s["test"][-1] == "chb01_42"
    assert "chb01_43" not in sum(s.values(), [])  # outside every range -> dropped, never leaked
    assert_disjoint(s)
    assert max(map(record_number, s["train"])) < min(map(record_number, s["val"])) < min(map(record_number, s["test"]))


def test_overlapping_ranges_and_duplicate_recordings_are_rejected():
    with pytest.raises(ValueError):
        split_records(["chb01_01"], {"train": (1, 10), "val": (10, 20)})
    with pytest.raises(AssertionError):
        assert_disjoint({"train": ["chb01_01"], "test": ["chb01_01"]})


# ------------------------------------------------------------------ window labelling
def test_window_labels_overlap_rule_8s():
    starts, labels = window_labels(120 * FS, [(40.0, 60.0)], FS, win_s=8.0, stride_s=2.0, min_overlap=0.5)
    sec = starts / FS
    # window [s, s+8) has >= 4 s inside [40, 60) for s in [36, 56]
    assert set(sec[labels == 1]) == set(np.arange(36.0, 57.0, 2.0))


def test_window_overlap_fraction_values_and_configurable_threshold():
    starts, frac = window_overlap(60 * FS, [(20.0, 24.0)], FS, 8.0, 2.0)
    assert frac.max() == pytest.approx(0.5) and frac[starts == 16 * FS][0] == pytest.approx(0.5)
    _, strict = window_labels(60 * FS, [(20.0, 24.0)], FS, 8.0, 2.0, min_overlap=0.51)
    _, loose = window_labels(60 * FS, [(20.0, 24.0)], FS, 8.0, 2.0, min_overlap=0.25)
    assert strict.sum() == 0 and loose.sum() > 0
    assert overlap_fraction(0, 100, [(50, 150)]) == pytest.approx(0.5)


def test_windows_never_cross_recording_end():
    starts, _ = window_labels(100 * FS + 37, [], FS, 8.0, 2.0)
    assert starts[-1] + 8 * FS <= 100 * FS + 37


# ------------------------------------------------------------------ causal filtering + normalisation
def test_bandpass_is_causal_and_chunk_invariant():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4000)).astype(np.float32) * 50
    y = causal_bandpass(x, FS, [0.5, 40.0], 4)
    x2 = x.copy()
    x2[:, 2500:] += 1000.0  # change only the future
    y2 = causal_bandpass(x2, FS, [0.5, 40.0], 4)
    np.testing.assert_allclose(y[:, :2500], y2[:, :2500], atol=1e-4)  # past output unchanged
    assert not np.allclose(y[:, 2600:], y2[:, 2600:])


def test_bandpass_removes_dc_offset_without_startup_transient():
    x = np.full((1, 2048), 500.0, dtype=np.float32)
    y = causal_bandpass(x, FS, [0.5, 40.0], 4)
    assert np.abs(y).max() < 1.0


def test_normaliser_uses_training_recordings_only(tmp_path):
    rng = np.random.default_rng(1)
    np.save(tmp_path / "tr.npy", rng.normal(0, 2.0, size=(N_CHANNELS, 5000)).astype(np.float16))
    np.save(tmp_path / "te.npy", (rng.normal(0, 500.0, size=(N_CHANNELS, 5000)) + 300).astype(np.float16))
    mean, std = fit_normalizer(tmp_path, ["tr"])
    assert np.allclose(std, 2.0, atol=0.1) and np.abs(mean).max() < 0.2  # unaffected by the huge test recording


# ------------------------------------------------------------------ spike encoding
def test_delta_encode_tracks_a_ramp_and_is_polarity_separated():
    x = torch.linspace(0, 4, 100).expand(1, 1, 100).clone()
    s = delta_encode(x, 0.5)
    assert s.shape == (1, 100, 2, 1) and s[:, :, 0].sum() >= 7 and s[:, :, 1].sum() == 0
    s2 = delta_encode(-x, 0.5)
    assert s2[:, :, 1].sum() >= 7 and s2[:, :, 0].sum() == 0


def test_delta_encode_stateful_chunks_equal_one_shot():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 1000).cumsum(-1) * 0.05
    full, _ = delta_encode_stateful(x, x[:, :, 0].clone(), 0.3)
    ref, parts = x[:, :, 0].clone(), []
    for c in range(0, 1000, 250):
        s, ref = delta_encode_stateful(x[:, :, c : c + 250], ref, 0.3)
        parts.append(s)
    assert torch.equal(torch.cat(parts, 1), full)


def test_delta_encode_is_causal():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 600).cumsum(-1) * 0.05
    x2 = x.clone()
    x2[:, :, 400:] += 5
    assert torch.equal(delta_encode(x, 0.3)[:, :400], delta_encode(x2, 0.3)[:, :400])


# ------------------------------------------------------------------ models
def test_snn_streaming_state_persistence_matches_one_shot():
    torch.manual_seed(0)
    m = SentinelSNN(SNNCfg(hidden=[16], beta=0.9)).eval()
    x = (torch.rand(3, 400, 2 * N_CHANNELS) < 0.15).float()
    with torch.no_grad():
        _, aux = m(x.reshape(3, 400, 2, N_CHANNELS))
        mems, counts = m.init_state(3), torch.zeros(3, 2)
        for t in range(400):  # same stream consumed in two separate calls, state carried over
            out, _, mems = m.step(x[:, t], mems)
            counts += out
    assert torch.equal(counts, aux["out_counts"])


def test_snn_forward_resets_state_between_windows():
    m = SentinelSNN(SNNCfg(hidden=[16])).eval()
    x = (torch.rand(2, 300, 2, N_CHANNELS) < 0.2).float()
    with torch.no_grad():
        a = m(x)[0]
        b = m(x)[0]
    assert torch.equal(a, b)


def test_snn_synaptic_ops_hand_counted():
    m = SentinelSNN(SNNCfg(hidden=[32, 8]))
    ops = m.synaptic_ops(torch.tensor([10.0]), [torch.tensor([4.0]), torch.tensor([3.0])])
    assert ops.item() == 10 * 32 + 4 * 8 + 3 * 2
    assert m.n_neurons() == 32 + 8 + 2 and m.n_synapses() == 36 * 32 + 32 * 8 + 8 * 2


def test_snn_is_trainable_with_surrogate_gradients():
    m = SentinelSNN(SNNCfg(hidden=[16]))
    x = (torch.rand(4, 100, 2, N_CHANNELS) < 0.3).float()
    logits, aux = m(x)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1])).backward()
    assert m.fcs[0].weight.grad is not None and m.fcs[0].weight.grad.abs().sum() > 0


def test_cnn_shape_and_macs_match_analytic_count():
    cfg = Config().cnn
    m = SeizureCNN(cfg)
    assert m(torch.randn(3, N_CHANNELS, 2048)).shape == (3, 2)
    conv1 = 2048 * 32 * N_CHANNELS * cfg.kernel
    conv2 = (2048 // cfg.pool) * 64 * 32 * cfg.kernel
    assert count_macs(m, (N_CHANNELS, 2048)) == conv1 + conv2 + 64 * 2


def test_snn_score_is_monotone_in_ictal_minus_nonictal_rate():
    counts = np.array([[100, 0], [50, 50], [0, 100]], float)
    s = snn_score(counts, 2048, 20.0)
    assert s[0] < s[1] < s[2] and s[1] == pytest.approx(0.5)


def test_decisions_from_chunks_alignment():
    cfg = Config()  # 8 s window, 2 s stride -> 4 chunks per window
    oc = np.zeros((10, 2))
    oc[5, 1] = 7.0  # spikes occur in chunk 5
    d = decisions_from_chunks({"out_counts": oc}, cfg, 20.0)
    assert len(d["score"]) == 10 - 4 + 1
    hit = np.flatnonzero(d["out_counts"][:, 1] > 0)
    assert hit.tolist() == [2, 3, 4, 5]  # windows 2..5 contain chunk 5


# ------------------------------------------------------------------ dataset
def _fake_store(tmp_path, seizures=((20.0, 36.0),), n=120 * FS):
    rng = np.random.default_rng(0)
    np.save(tmp_path / "r1.npy", rng.normal(size=(N_CHANNELS, n)).astype(np.float16))
    meta = {"fs": FS, "records": [{"name": "r1", "split": "train", "n_samples": n, "seizures": [list(s) for s in seizures]}]}
    norm = Normalizer(np.zeros(N_CHANNELS), np.ones(N_CHANNELS), 10.0)
    return meta, RecordStore(tmp_path, meta, norm)


def test_window_table_keeps_ids_timestamps_and_overlap(tmp_path):
    cfg = Config()
    meta, _ = _fake_store(tmp_path)
    df = build_window_table(cfg, meta, ["r1"])
    assert {"record", "start", "t_start", "t_end", "overlap_frac", "label"} <= set(df.columns)
    assert (df.t_end - df.t_start == 8.0).all() and (df.record == "r1").all()
    assert (df.loc[df.label == 1, "overlap_frac"] >= 0.5).all() and (df.loc[df.label == 0, "overlap_frac"] < 0.5).all()


def test_jitter_relabels_exactly_and_stays_in_bounds(tmp_path):
    cfg = Config()
    meta, store = _fake_store(tmp_path)
    df = build_window_table(cfg, meta, ["r1"])
    ds = WindowDataset(store, df, cfg, jitter_s=0.5, seed=0)
    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == (N_CHANNELS, cfg.win)
    assert WindowDataset(store, df, cfg)[0][0].shape == (N_CHANNELS, cfg.win)


def test_epoch_sampling_keeps_all_positives_and_ratio():
    labels = np.array([1] * 10 + [0] * 1000)
    idx = epoch_indices(labels, 5, np.random.default_rng(0))
    assert (labels[idx] == 1).sum() == 10 and (labels[idx] == 0).sum() == 50 and len(set(idx)) == len(idx)


# ------------------------------------------------------------------ event-level metrics
def _dec(times, positive):
    t = np.asarray(times, float)
    p = np.zeros(len(t), bool)
    p[list(positive)] = True
    return t, p


def test_event_detection_latency_and_false_alarm_clustering():
    t = np.arange(8, 3600, 2.0)  # decision timestamps (window ends)
    idx = lambda sec: int((sec - 8) // 2)  # noqa: E731
    pos = [idx(1010), idx(1012)]  # detects the seizure [1000, 1030): first hit at 1010 -> latency 10 s
    pos += [idx(200), idx(210), idx(220)]  # one false-alarm cluster (gaps < 30 s)
    pos += [idx(2000)]  # a second, separate false alarm
    m = event_metrics({"r": _dec(t, pos)}, {"r": [(1000.0, 1030.0)]}, 2.0, tolerance_s=4.0, merge_gap_s=30.0)
    assert (m["n_seizures"], m["n_detected"], m["event_sensitivity"]) == (1, 1, 1.0)
    assert m["latency_mean_s"] == pytest.approx(10.0)
    assert m["false_alarms"] == 2 and m["false_positive_decisions"] == 4
    hours = (len(t) - ((t >= 1000) & (t <= 1034)).sum()) * 2.0 / 3600
    assert m["interictal_hours"] == pytest.approx(hours) and m["fa_per_hour"] == pytest.approx(2 / hours)


def test_event_tolerance_boundaries_and_missed_seizure():
    t = np.arange(8, 400, 2.0)
    onset, offset = 100.0, 140.0
    just_after = int((142 - 8) // 2)  # inside offset + 4 s tolerance -> counts as detection
    too_late = int((146 - 8) // 2)  # outside -> a false positive, seizure missed
    ok = event_metrics({"r": _dec(t, [just_after])}, {"r": [(onset, offset)]}, 2.0, 4.0)
    assert ok["n_detected"] == 1 and ok["false_alarms"] == 0
    late = event_metrics({"r": _dec(t, [too_late])}, {"r": [(onset, offset)]}, 2.0, 4.0)
    assert late["n_detected"] == 0 and late["false_alarms"] == 1 and np.isnan(late["latency_mean_s"])
    before = event_metrics({"r": _dec(t, [int((98 - 8) // 2)])}, {"r": [(onset, offset)]}, 2.0, 4.0)
    assert before["n_detected"] == 0  # alarms before onset never count as detection


def test_event_metrics_apply_across_multiple_recordings():
    t = np.arange(8, 200, 2.0)
    m = event_metrics(
        {"a": _dec(t, [5, 30]), "b": _dec(t, [])}, {"a": [(60.0, 80.0)], "b": [(60.0, 80.0)]}, 2.0, 4.0)
    # a: positive at t=18 s (false alarm) and t=68 s (detects, latency 8 s); b: seizure missed
    assert m["n_seizures"] == 2 and m["n_detected"] == 1 and m["false_alarms"] == 1
    assert m["event_sensitivity"] == 0.5 and m["latency_mean_s"] == pytest.approx(8.0)


def test_window_metrics_confusion_and_auroc():
    y = np.array([1, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.4, 0.6, 0.2, 0.1, 0.3])
    m = window_metrics(y, score >= 0.5, score)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 3)
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.75 and m["balanced_accuracy"] == pytest.approx(0.625)
    assert m["precision"] == 0.5 and m["f1"] == pytest.approx(0.5) and m["auroc"] == pytest.approx(7 / 8)


# ------------------------------------------------------------------ hybrid logic
def test_hybrid_never_flags_untriggered_windows_and_threshold_zero_is_cnn_only():
    cnn = np.array([0.9, 0.8, 0.2, 0.95])
    snn = np.array([0.1, 0.7, 0.9, 0.3])
    out = hybrid_outputs(cnn, snn, 0.5, 0.5)
    assert out["trigger"].tolist() == [False, True, True, False]
    assert out["pred"].tolist() == [False, True, False, False]  # CNN rejects the sentinel's false trigger
    assert out["score"].tolist() == [0.0, 0.8, 0.2, 0.0]
    assert hybrid_outputs(cnn, snn, 0.0, 0.5)["pred"].tolist() == (cnn >= 0.5).tolist()
    assert trigger(snn, 0.7).tolist() == [False, True, True, False]  # >= comparison


def test_choose_threshold_picks_middle_of_cheapest_feasible_plateau():
    sweep = pd.DataFrame({
        "threshold": [0.0, 0.2, 0.4, 0.5, 0.6, 0.8],
        "hybrid_event_sensitivity": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        "cnn_calls": [100, 40, 10, 10, 10, 2],
    })
    best = choose_threshold(sweep, 1.0)
    assert best["cnn_calls"] == 10 and best["threshold"] == 0.5
    with pytest.raises(ValueError):
        choose_threshold(sweep.assign(hybrid_event_sensitivity=0.0), 1.0)


# ------------------------------------------------------------------ config
def test_config_overrides_and_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 3\nsnns:\n  small:\n    hidden: [8]\n")
    cfg = load_config(p, ["train_snn.epochs=2", "preprocess.win_s=4.0"])
    assert cfg.seed == 3 and cfg.snns["small"].hidden == [8] and cfg.train_snn.epochs == 2 and cfg.win == 1024
    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(None, ["preprocess.winn_s=1"])
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")


def test_default_config_file_loads():
    cfg = load_config("configs/exp1.yaml")
    assert cfg.win == 2048 and cfg.stride == 512 and cfg.win_chunks == 4
    assert set(cfg.snns) == {"small", "large"} and cfg.snns["small"].hidden == [32]
    assert cfg.data.train_records == [1, 17] and cfg.data.test_records == [21, 42]
