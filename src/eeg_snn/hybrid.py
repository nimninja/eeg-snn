"""The three systems, the sentinel threshold sweep and threshold selection.

System A  always-on CNN         : CNN on every decision window.
System B  always-on SNN         : SNN score >= snn_only_threshold.
System C  hybrid (NeuroMorph)   : if SNN score >= activation threshold, run the CNN on the latest
                                  buffered window and use its decision; otherwise predict non-ictal.

The CNN is deterministic, so its probability for every window is computed once and the hybrid
simply masks it with the sentinel trigger. Using the same probabilities in A and C guarantees the
hybrid uses exactly System A's CNN weights; skipped windows cost zero CNN operations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .metrics import event_metrics, window_metrics


def trigger(snn_score: np.ndarray, threshold: float) -> np.ndarray:
    """Sentinel activation: the CNN is invoked when the SNN score reaches the threshold."""
    return np.asarray(snn_score) >= threshold


def hybrid_outputs(cnn_prob: np.ndarray, snn_score: np.ndarray, threshold: float, cnn_threshold: float) -> dict[str, np.ndarray]:
    trig = trigger(snn_score, threshold)
    return {"trigger": trig, "pred": trig & (cnn_prob >= cnn_threshold), "score": np.where(trig, cnn_prob, 0.0)}


def seizures_of(df: pd.DataFrame, meta: dict) -> dict[str, list[tuple[float, float]]]:
    by = {r["name"]: [tuple(s) for s in r["seizures"]] for r in meta["records"]}
    return {r: by[r] for r in df["record"].unique()}


def per_record_decisions(df: pd.DataFrame, pred: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for rec, g in df.assign(_pred=pred).groupby("record", sort=False):
        out[rec] = (g["t_end"].to_numpy(), g["_pred"].to_numpy(bool))
    return out


def evaluate_system(
    df: pd.DataFrame, pred: np.ndarray, score: np.ndarray, meta: dict, cfg: Config, cnn_calls: int, sop_total: float, macs_per_call: int
) -> dict:
    """Window- and event-level metrics plus operation counts for one system on one split."""
    e = cfg.eval
    win = window_metrics(df["label"].to_numpy(), pred, score)
    ev = event_metrics(per_record_decisions(df, pred), seizures_of(df, meta), cfg.preprocess.stride_s, e.event_tolerance_s, e.merge_gap_s)
    n = len(df)
    return {
        "window": win,
        "event": ev,
        "cost": {
            "decisions": n,
            "cnn_calls": int(cnn_calls),
            "cnn_call_fraction": cnn_calls / n if n else float("nan"),
            "cnn_macs": float(cnn_calls) * macs_per_call,
            "snn_sops": float(sop_total),
            "total_ops_unweighted": float(cnn_calls) * macs_per_call + float(sop_total),
        },
    }


def sweep_thresholds(
    df: pd.DataFrame, cnn_prob: np.ndarray, snn_scores: np.ndarray, meta: dict, cfg: Config, thresholds: np.ndarray,
    sop_total: float, macs_per_call: int,
) -> pd.DataFrame:
    """Evaluate the hybrid and the sentinel alone at every candidate activation threshold."""
    e = cfg.eval
    seiz = seizures_of(df, meta)
    y = df["label"].to_numpy()
    rows = []
    for thr in thresholds:
        out = hybrid_outputs(cnn_prob, snn_scores, thr, e.cnn_threshold)
        sent = trigger(snn_scores, thr)
        ev_h = event_metrics(per_record_decisions(df, out["pred"]), seiz, cfg.preprocess.stride_s, e.event_tolerance_s, e.merge_gap_s)
        ev_s = event_metrics(per_record_decisions(df, sent), seiz, cfg.preprocess.stride_s, e.event_tolerance_s, e.merge_gap_s)
        wm = window_metrics(y, out["pred"], out["score"])
        calls = int(out["trigger"].sum())
        rows.append(
            {
                "threshold": float(thr),
                "sentinel_event_sensitivity": ev_s["event_sensitivity"],
                "hybrid_event_sensitivity": ev_h["event_sensitivity"],
                "hybrid_n_detected": ev_h["n_detected"],
                "cnn_calls": calls,
                "cnn_call_pct": 100.0 * calls / len(df),
                "cnn_reduction_pct": 100.0 * (1 - calls / len(df)),
                "hybrid_fa_per_hour": ev_h["fa_per_hour"],
                "sentinel_fa_per_hour": ev_s["fa_per_hour"],
                "hybrid_latency_mean_s": ev_h["latency_mean_s"],
                "window_sensitivity": wm["sensitivity"],
                "window_specificity": wm["specificity"],
                "total_ops_unweighted": calls * macs_per_call + sop_total,
            }
        )
    return pd.DataFrame(rows)


def threshold_grid(scores: np.ndarray, n: int) -> np.ndarray:
    """Uniform grid on [0, 1] merged with score quantiles so the sweep resolves where the scores live."""
    q = np.quantile(scores, np.linspace(0, 1, n)) if len(scores) else np.array([])
    return np.unique(np.concatenate([np.linspace(0.0, 1.0, n), q, [0.0]]))


def choose_threshold(
    sweep: pd.DataFrame, required_sensitivity: float, min_window_sensitivity: float | None = None, max_latency_s: float | None = None
) -> dict:
    """Threshold with the fewest CNN calls that keeps validation detection performance.

    Feasible = hybrid event sensitivity >= ``required_sensitivity``, and (optionally) hybrid window-level
    sensitivity >= ``min_window_sensitivity`` and mean detection latency <= ``max_latency_s``. The extra
    constraints exist because a validation set with a single seizure cannot constrain the threshold through
    event sensitivity alone (one triggered window already "detects" the event).

    Several thresholds can give the same (minimal) call count, i.e. identical behaviour on the validation
    recordings. The highest of them sits exactly on the edge of the sensitivity cliff, so we take the
    middle of that plateau (a maximum-margin choice made on validation data only). Threshold 0 reproduces
    the CNN-only system, so the feasible set is non-empty whenever the constraints are no stricter than the
    CNN-only validation performance.
    """
    ok = sweep["hybrid_event_sensitivity"] >= required_sensitivity - 1e-12
    if min_window_sensitivity is not None:
        ok &= sweep["window_sensitivity"] >= min_window_sensitivity - 1e-12
    if max_latency_s is not None:
        ok &= sweep["hybrid_latency_mean_s"] <= max_latency_s + 1e-12
    feas = sweep[ok]
    if feas.empty:
        raise ValueError(f"no threshold satisfies the validation constraints (event sensitivity >= {required_sensitivity:.2f}, "
                         f"window sensitivity >= {min_window_sensitivity}, latency <= {max_latency_s})")
    plateau = feas[feas["cnn_calls"] == feas["cnn_calls"].min()].sort_values("threshold")
    best = plateau.iloc[len(plateau) // 2]
    return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in best.to_dict().items()}
