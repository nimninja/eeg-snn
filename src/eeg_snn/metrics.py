"""Window-level and event-level metrics.

Event-level definitions (identical for every system, see README):

* A *decision* is made every ``stride_s`` seconds on the latest ``win_s`` seconds of EEG and is
  timestamped at the window END (the moment the decision becomes available; no future samples).
* A seizure (onset, offset) is **detected** if at least one positive decision has timestamp in
  ``[onset, offset + tolerance]``.
* **Detection latency** = timestamp of the first such positive decision - onset (seconds).
* A positive decision outside every ``[onset, offset + tolerance]`` span is a **false-positive decision**.
  False-positive decisions less than ``merge_gap_s`` apart are merged into one **false alarm**.
* **False alarms per hour** = false alarms / interictal hours, where interictal time excludes the
  decisions inside seizure spans.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def window_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict[str, float]:
    """Window-level metrics from labels, binary predictions and (optional) continuous scores."""
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp = int((y & pred).sum())
    tn = int((~y & ~pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) and not np.isnan(sens) else 0.0
    out = {
        "accuracy": (tp + tn) / max(len(y), 1),
        "balanced_accuracy": float(np.nanmean([sens, spec])),
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "auroc": float("nan"),
        "auprc": float("nan"),
    }
    if score is not None and 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, score))
        out["auprc"] = float(average_precision_score(y, score))
    return out


def event_metrics(
    decisions: dict[str, tuple[np.ndarray, np.ndarray]],
    seizures: dict[str, list[tuple[float, float]]],
    stride_s: float,
    tolerance_s: float = 4.0,
    merge_gap_s: float = 30.0,
) -> dict:
    """Event-level metrics. ``decisions[record] = (timestamps_s, positive_bool)``, chronological."""
    n_sz = n_det = fp_dec = n_fa = 0
    latencies: list[float] = []
    event_decisions = total_decisions = 0
    per_seizure = []
    for rec, (t, pred) in decisions.items():
        t, pred = np.asarray(t, float), np.asarray(pred, bool)
        in_event = np.zeros(len(t), bool)
        for onset, offset in seizures.get(rec, []):
            n_sz += 1
            span = (t >= onset) & (t <= offset + tolerance_s)
            in_event |= span
            hit = span & pred
            detected = bool(hit.any())
            n_det += detected
            lat = float(t[hit][0] - onset) if detected else None
            if detected:
                latencies.append(lat)
            per_seizure.append({"record": rec, "onset": onset, "offset": offset, "detected": detected, "latency_s": lat})
        fp = pred & ~in_event
        fp_dec += int(fp.sum())
        ft = t[fp]
        if len(ft):
            n_fa += 1 + int((np.diff(ft) > merge_gap_s).sum())
        event_decisions += int(in_event.sum())
        total_decisions += len(t)
    hours = (total_decisions - event_decisions) * stride_s / 3600.0
    return {
        "n_seizures": n_sz,
        "n_detected": n_det,
        "event_sensitivity": n_det / n_sz if n_sz else float("nan"),
        "false_alarms": n_fa,
        "false_positive_decisions": fp_dec,
        "interictal_hours": hours,
        "fa_per_hour": n_fa / hours if hours > 0 else float("nan"),
        "latency_mean_s": float(np.mean(latencies)) if latencies else float("nan"),
        "latency_median_s": float(np.median(latencies)) if latencies else float("nan"),
        "per_seizure": per_seizure,
    }
