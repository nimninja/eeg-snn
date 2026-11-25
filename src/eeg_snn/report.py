"""Comparative results tables, populated only from results.json written by the evaluate stage."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .utils import load_json


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    fmt = {
        "int": lambda: f"{int(v):,}", "f2": lambda: f"{v:.2f}", "f3": lambda: f"{v:.3f}", "f4": lambda: f"{v:.4f}",
        "pct": lambda: f"{v:.1f}%", "sci": lambda: f"{v:.2e}" if v else "0", "sec": lambda: f"{v:.1f} s", "str": lambda: str(v),
    }
    return fmt[kind]()


def _system_label(cfg: Config, s: str) -> str:
    if s == "cnn":
        return "CNN Only"
    kind, name = s.split("_", 1)
    size = "-".join(map(str, cfg.snns[name].hidden))
    return f"SNN-{name} ({size}) Only" if kind == "snn" else f"Hybrid (SNN-{name})"


def build_table(cfg: Config, res: dict, split: str, extended: bool) -> pd.DataFrame:
    systems = ["cnn"] + [k for n in cfg.snns for k in (f"snn_{n}", f"hybrid_{n}")]
    rows: dict[str, list[str]] = {}

    def add(label: str, fn, kind: str) -> None:
        rows[label] = [_fmt(fn(res[split][s]), kind) for s in systems]

    add("Seizures detected", lambda r: f"{r['event']['n_detected']}/{r['event']['n_seizures']}", "str")
    add("Event sensitivity", lambda r: r["event"]["event_sensitivity"], "f2")
    add("False alarms/hour", lambda r: r["event"]["fa_per_hour"], "f2")
    add("Detection latency (mean)", lambda r: r["event"]["latency_mean_s"], "sec")
    add("AUROC (window level)", lambda r: r["window"]["auroc"], "f4")
    add("CNN inference calls", lambda r: r["cost"]["cnn_calls"], "int")
    add("CNN computation reduction", lambda r: 100 * (1 - r["cost"]["cnn_calls"] / r["cost"]["decisions"]), "pct")
    add("CNN MACs", lambda r: r["cost"]["cnn_macs"], "sci")
    add("SNN synaptic ops (SOPs)", lambda r: r["cost"]["snn_sops"], "sci")
    add("Total ops, unweighted MAC+SOP", lambda r: r["cost"]["total_ops_unweighted"], "sci")
    if extended:
        add("False alarms (count)", lambda r: r["event"]["false_alarms"], "int")
        add("False-positive decisions", lambda r: r["event"]["false_positive_decisions"], "int")
        add("Interictal hours evaluated", lambda r: r["event"]["interictal_hours"], "f2")
        add("Window sensitivity", lambda r: r["window"]["sensitivity"], "f3")
        add("Window specificity", lambda r: r["window"]["specificity"], "f4")
        add("Window precision", lambda r: r["window"]["precision"], "f3")
        add("Window F1", lambda r: r["window"]["f1"], "f3")
        add("Window balanced accuracy", lambda r: r["window"]["balanced_accuracy"], "f3")
        add("Window accuracy", lambda r: r["window"]["accuracy"], "f4")
        add("AUPRC (window level)", lambda r: r["window"]["auprc"], "f3")
    return pd.DataFrame(rows, index=[_system_label(cfg, s) for s in systems]).T


def sentinel_table(cfg: Config, res: dict) -> pd.DataFrame:
    rows = {}
    for n in cfg.snns:
        st = res["test"][f"snn_{n}"]["stream"]
        m = res["models"][f"snn_{n}"]
        rows[f"SNN-{n}"] = {
            "layer sizes": "-".join(map(str, m["layer_sizes"])),
            "neurons": m["neurons"], "synapses": m["synapses"], "parameters": m["params"],
            "input event density (events/sample/electrode-polarity)": f"{st['input_event_density']:.4f}",
            "hidden firing rate (spikes/neuron/step)": ", ".join(f"{r:.4f}" for r in st["hidden_rates"]),
            "output firing rate non-ictal, ictal (spikes/step)": ", ".join(f"{r:.4f}" for r in st["output_rates"]),
            "SOPs per second of EEG": f"{st['sop_total'] / st['seconds']:.0f}",
        }
    rows["CNN"] = {"layer sizes": f"{res['models']['cnn']['macs_per_call']:,} MACs/call", "parameters": res["models"]["cnn"]["params"]}
    return pd.DataFrame(rows).T.fillna("")


def per_record_diagnostics(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Per-recording breakdown for validation/test: CNN false positives, sentinel trigger rate, signal statistics.

    Diagnostic only (explains behaviour); nothing here is used to tune any parameter.
    """
    from scipy.stats import spearmanr

    from .data.dataset import load_data

    data = load_data(cfg)
    thr = load_json(cfg.out / "threshold.json")["thresholds"]
    rows = []
    for split in ("val", "test"):
        pred = pd.read_csv(cfg.out / f"predictions_{split}.csv")
        for rec, g in pred.groupby("record", sort=False):
            x = data.store.full(rec)  # z-scored with TRAIN statistics
            row = {
                "split": split, "record": rec, "windows": len(g), "ictal_windows": int(g.label.sum()),
                "cnn_positive_windows": int(g.pred_cnn.sum()), "cnn_false_positive_windows": int((g.pred_cnn & (g.label == 0)).sum()),
                "mean_abs_sample_diff_z": float(np.abs(np.diff(x, axis=1)).mean()),
                "clipped_pct": float(100 * (np.abs(x) >= cfg.preprocess.clip_sigma - 1e-6).mean()),
            }
            for n in cfg.snns:
                row[f"trigger_pct_{n}"] = float(100 * g[f"trigger_hybrid_{n}"].mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    test = df[df.split == "test"]
    corr = {}
    for n in cfg.snns:
        rho, p = spearmanr(test["mean_abs_sample_diff_z"], test[f"trigger_pct_{n}"])
        corr[n] = {"spearman_rho_trigger_vs_hf_content": float(rho), "p": float(p), "n_records": len(test), "frozen_threshold": thr[n]["threshold"]}
    return df, corr


def make_report(cfg: Config, logger: logging.Logger) -> None:
    res = load_json(cfg.out / "results.json")
    thr = load_json(cfg.out / "threshold.json")
    parts = [
        "# NeuroMorph Experiment 1: results (generated from `results.json`)\n",
        f"Patient {cfg.data.patient}; split train {cfg.data.train_records}, val {cfg.data.val_records}, test {cfg.data.test_records} (recording numbers).\n",
        "Sentinel activation thresholds were chosen and frozen on the **validation** recordings only:\n",
    ]
    for n, v in thr["thresholds"].items():
        parts.append(f"- SNN-{n}: threshold **{v['threshold']:.4f}** (required validation event sensitivity {v['required_event_sensitivity']:.2f})")
    parts.append("\n## Test recordings (main table)\n")
    main = build_table(cfg, res, "test", extended=False)
    parts.append(main.to_markdown())
    parts.append("\n## Test recordings (extended)\n")
    ext = build_table(cfg, res, "test", extended=True)
    parts.append(ext.to_markdown())
    parts.append("\n## Validation recordings (used for threshold selection)\n")
    val = build_table(cfg, res, "val", extended=True)
    parts.append(val.to_markdown())
    parts.append("\n## Sentinel and model statistics (test streaming replay)\n")
    parts.append(sentinel_table(cfg, res).to_markdown())
    diag, corr = per_record_diagnostics(cfg)
    diag.to_csv(cfg.out / "per_record_diagnostics.csv", index=False)
    parts.append("\n## Per-recording diagnostics (explanatory only; nothing was tuned on this)\n")
    parts.append(diag.round(3).to_markdown(index=False))
    parts.append("\nSpearman correlation across test recordings between sentinel trigger rate and high-frequency content "
                 "(mean absolute sample-to-sample change of the normalised EEG):\n")
    for n, c in corr.items():
        parts.append(f"- SNN-{n}: rho = {c['spearman_rho_trigger_vs_hf_content']:.2f} (p = {c['p']:.3g}, {c['n_records']} recordings)")
    lit = {k: v for k, v in res["test"].get("extra", {}).items()}
    if lit:
        parts.append("\n## Literal event-sensitivity-only threshold rule (reported for transparency, test recordings)\n")
        parts.append("With one validation seizure, 'fewest CNN calls while detecting it' is satisfied by an almost silent sentinel. "
                     "These are the results at those thresholds:\n")
        tab = pd.DataFrame({
            k: {
                "seizures detected": f"{v['event']['n_detected']}/{v['event']['n_seizures']}",
                "false alarms/hour": f"{v['event']['fa_per_hour']:.2f}",
                "mean latency": f"{v['event']['latency_mean_s']:.1f} s",
                "AUROC (window)": f"{v['window']['auroc']:.3f}",
                "window sensitivity": f"{v['window']['sensitivity']:.3f}",
                "CNN calls": f"{v['cost']['cnn_calls']:,}",
                "CNN computation reduction": f"{100 * (1 - v['cost']['cnn_call_fraction']):.1f}%",
            } for k, v in lit.items()
        })
        parts.append(tab.to_markdown())
    parts.append(
        "\n*Notes.* CNN reduction = fraction of the always-on CNN's inference calls that were skipped. "
        "That is an inference-count reduction, not a hardware duty cycle or an energy saving. "
        "MACs (CNN) and SOPs (SNN) are different operations; the unweighted sum is a convenience count only.\n"
    )
    (cfg.out / "results_table.md").write_text("\n".join(parts))
    main.to_csv(cfg.out / "results_table_test.csv")
    val.to_csv(cfg.out / "results_table_val.csv")
    logger.info("wrote results_table.md\n%s", main.to_string())
