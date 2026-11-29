"""The 12 required figures, saved as PNG, SVG and PDF.

All figures are generated from files written by earlier stages (no recomputation of results). Figures
that overlay *test* curves on threshold sweeps are for display only: the activation threshold was frozen
on validation recordings before the test set was scored.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .config import Config  # noqa: E402
from .data.chbmit import CHANNELS  # noqa: E402
from .data.dataset import Data, WindowDataset, load_data  # noqa: E402
from .encoding import delta_encode  # noqa: E402
from .train import load_model  # noqa: E402
from .utils import load_json  # noqa: E402

BLUE, VERM, GREEN, PINK, ORANGE, SKY, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7a7a7a"
SNN_COLORS = [VERM, PINK, SKY, GREY]
HYB_COLORS = [GREEN, ORANGE, "#117733", "#882255"]
SEIZ = "#f4c7c3"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "lines.linewidth": 1.4,
        "font.family": "sans-serif", "svg.fonttype": "none", "pdf.fonttype": 42,
    })


class Ctx:
    """Everything the figure functions read."""

    def __init__(self, cfg: Config, logger: logging.Logger):
        self.cfg, self.log = cfg, logger
        self.data: Data = load_data(cfg)
        self.res = load_json(cfg.out / "results.json")
        self.thr = load_json(cfg.out / "threshold.json")["thresholds"]
        self.pred = {s: pd.read_csv(cfg.out / f"predictions_{s}.csv") for s in ("val", "test")}
        self.dec = {s: pd.read_csv(cfg.out / "scores" / f"{s}_decisions.csv") for s in ("val", "test")}
        self.names = list(cfg.snns)
        self.fig_dir = cfg.out / "figures"
        for ext in ("png", "svg", "pdf"):
            (self.fig_dir / ext).mkdir(parents=True, exist_ok=True)
        self.color = {"cnn": BLUE}
        for i, n in enumerate(self.names):
            self.color[f"snn_{n}"] = SNN_COLORS[i % 4]
            self.color[f"hybrid_{n}"] = HYB_COLORS[i % 4]

    def label(self, system: str) -> str:
        if system == "cnn":
            return "CNN only"
        kind, name = system.split("_", 1)
        size = "-".join(map(str, self.cfg.snns[name].hidden))
        return f"SNN-{name} ({size}) only" if kind == "snn" else f"Hybrid (SNN-{name})"

    def short(self, name: str) -> str:
        return f"SNN-{name} ({'-'.join(map(str, self.cfg.snns[name].hidden))})"

    def systems(self) -> list[str]:
        out = ["cnn"]
        for n in self.names:
            out += [f"snn_{n}", f"hybrid_{n}"]
        return out

    def save(self, fig, name: str) -> None:
        for ext in ("png", "svg", "pdf"):
            fig.savefig(self.fig_dir / ext / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        self.log.info("figure %s", name)

    def example_record(self, split: str = "test", k: int = 0) -> tuple[str, tuple[float, float]]:
        recs = [r for r in self.data.meta["records"] if r["split"] == split and r["seizures"]]
        r = recs[min(k, len(recs) - 1)]
        return r["name"], tuple(r["seizures"][0])

    def gate_scores(self, split: str, name: str) -> np.ndarray:
        p = self.pred[split]
        return np.where(p[f"trigger_hybrid_{name}"], p["cnn_prob"], 0.0)


def _shade(ax, onset: float, offset: float, scale: float = 1.0) -> None:
    ax.axvspan(onset / scale, offset / scale, color=SEIZ, alpha=0.8, lw=0, zorder=0)


# --------------------------------------------------------------------------- 1. raw EEG
def fig_raw_eeg(c: Ctx) -> None:
    rec, (on, off) = c.example_record()
    fs = c.cfg.preprocess.fs
    a, b = int(max(0, on - 40) * fs), int((off + 40) * fs)
    x = np.asarray(c.data.store.raw(rec)[:, a:b], dtype=np.float32)
    t = np.arange(a, b) / fs - on
    chans = [0, 2, 4, 6, 8, 10, 12, 14]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    _shade(ax, 0, off - on)
    step = 4 * np.median(np.std(x[chans], axis=1))
    for i, ch in enumerate(chans):
        ax.plot(t, x[ch] - i * step, color="k", lw=0.5)
    ax.set_yticks([-i * step for i in range(len(chans))], [CHANNELS[ch] for ch in chans])
    ax.set_xlabel("Time relative to seizure onset (s)")
    ax.set_title(f"CHB-MIT {rec}: band-passed EEG (0.5-40 Hz, causal) with annotated seizure")
    ax.grid(False)
    ax.add_artist(plt.Line2D([0.02, 0.02], [0.08, 0.08 + 100 / (step * len(chans))], transform=ax.transAxes, color="k", lw=2))
    ax.text(0.03, 0.08, "100 uV", transform=ax.transAxes, fontsize=8)
    ax.legend(handles=[Patch(color=SEIZ, label="annotated seizure")], loc="upper left")
    c.save(fig, "fig01_raw_eeg_with_seizure")


# --------------------------------------------------------------------------- 2. spike encoding
def fig_spike_encoding(c: Ctx) -> None:
    rec, (on, _) = c.example_record()
    fs = c.cfg.preprocess.fs
    thr = c.cfg.snns[c.names[0]].enc_threshold
    a, b = int((on - 4) * fs), int((on + 4) * fs)
    x = c.data.store.window(rec, a, b - a)
    t = np.arange(b - a) / fs - 4.0
    ch = int(np.argmax(np.abs(x[:, int(4 * fs) :]).std(axis=1)))
    xt = torch.from_numpy(x)[None]
    ref, up, dn = x[ch, 0], [], []
    refs = []
    for v in x[ch]:
        refs.append(ref)
        up.append(v - ref >= thr)
        dn.append(v - ref <= -thr)
        ref += thr * (float(up[-1]) - float(dn[-1]))
    sp = delta_encode(xt, thr)[0].numpy()  # (T, 2, C)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    a1.plot(t, x[ch], color="k", lw=0.8, label=f"EEG {CHANNELS[ch]} (z-scored)")
    a1.step(t, refs, color=VERM, lw=0.9, where="post", label=f"delta-encoder reference (threshold {thr})")
    a1.axvline(0, color=GREY, ls="--", lw=0.8)
    a1.set_ylabel("Amplitude (z-score)")
    a1.legend(loc="upper left", ncol=2)
    a1.set_title("Delta-modulation spike encoding around seizure onset (dashed line)")
    for j, ci in enumerate([ch] + [k for k in (0, 5, 10) if k != ch][:3]):
        up_t, dn_t = t[sp[:, 0, ci] > 0], t[sp[:, 1, ci] > 0]
        a2.vlines(up_t, 2 * j + 0.1, 2 * j + 0.9, color=BLUE, lw=0.5)
        a2.vlines(dn_t, 2 * j + 1.0, 2 * j + 1.8, color=VERM, lw=0.5)
    a2.set_yticks([0.5, 1.4, 2.5, 3.4, 4.5, 5.4, 6.5, 7.4], [f"{CHANNELS[ci]} {s}" for ci in [ch] + [k for k in (0, 5, 10) if k != ch][:3] for s in ("+", "-")], fontsize=6)
    a2.axvline(0, color=GREY, ls="--", lw=0.8)
    a2.set_xlabel("Time relative to seizure onset (s)")
    a2.set_ylabel("Electrode / polarity")
    a2.legend(handles=[Line2D([], [], color=BLUE, label="positive event"), Line2D([], [], color=VERM, label="negative event")], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    a2.grid(False)
    c.save(fig, "fig02_eeg_to_spike_encoding")


# --------------------------------------------------------------------------- 3. SNN raster
def fig_snn_raster(c: Ctx) -> None:
    rec, _ = c.example_record()
    df = c.data.tables["test"]
    sub = df[(df.record == rec) & (df.label == 1)]
    row = sub.iloc[0]
    ds = WindowDataset(c.data.store, pd.DataFrame([row]), c.cfg)
    x, _ = ds[0]
    for n in c.names:
        m = load_model("snn", c.cfg.out / f"snn_{n}" / "best.pt", c.cfg, n)
        with torch.no_grad():
            spikes = delta_encode(x[None], c.cfg.snns[n].enc_threshold)
            logits, aux = m(spikes, record=True)
        tr = aux["trace"]
        fs = c.cfg.preprocess.fs
        panels = [("Input events (+/- per electrode)", tr["input"][0].numpy())] + [(f"Hidden LIF {i + 1} ({h.shape[-1]})", h[0].numpy()) for i, h in enumerate(tr["hidden"])] + [("Output (non-ictal, ictal)", tr["out"][0].numpy())]
        heights = [max(1.0, p[1].shape[1] / 18) for p in panels]
        fig, axs = plt.subplots(len(panels), 1, figsize=(8, 1.3 + 1.1 * sum(heights) ** 0.9), sharex=True, gridspec_kw={"height_ratios": heights})
        for ax, (title, mat) in zip(np.atleast_1d(axs), panels):
            ti, ni = np.nonzero(mat)
            ax.scatter(ti / fs, ni, s=0.6, marker="|", color="k", linewidths=0.4)
            ax.set_ylim(-0.5, mat.shape[1] - 0.5)
            ax.set_ylabel("neuron", fontsize=7)
            ax.set_title(title, fontsize=8, loc="left", pad=2)
            ax.grid(False)
        np.atleast_1d(axs)[-1].set_xlabel("Time within 8 s window (s)")
        np.atleast_1d(axs)[-1].set_yticks([0, 1], ["non-ictal", "ictal"])
        fig.suptitle(f"{c.short(n)} spiking activity on a seizure window ({rec}, window t={row.t_start:.0f}-{row.t_end:.0f} s)", fontsize=10, y=0.995)
        c.save(fig, f"fig03_snn_raster_{n}")


# --------------------------------------------------------------------------- 4. training curves
def fig_training_curves(c: Ctx) -> None:
    models = [("cnn", "CNN", c.cfg.out / "cnn")] + [(n, c.short(n), c.cfg.out / f"snn_{n}") for n in c.names]
    fig, axs = plt.subplots(2, len(models), figsize=(3.6 * len(models), 5.2), squeeze=False, constrained_layout=True)
    for j, (key, title, d) in enumerate(models):
        h = pd.DataFrame(load_json(d / "history.json"))
        best = load_json(d / "best.json")["best_epoch"]
        ax = axs[0, j]
        ax.plot(h.epoch, h.train_loss, color=BLUE, label="train (weighted, sampled)")
        v = h.dropna(subset=["val_loss"])
        ax.plot(v.epoch, v.val_loss, color=VERM, label="validation (full, unweighted)")
        ax.axvline(best, color=GREY, ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(title)
        if j == 0:
            ax.set_ylabel("Cross-entropy loss")
            ax.legend()
        ax = axs[1, j]
        ax.plot(v.epoch, v.val_auroc, color=BLUE, label="AUROC")
        ax.plot(v.epoch, v.val_sensitivity, color=VERM, label="sensitivity")
        ax.plot(v.epoch, v.val_specificity, color=GREEN, label="specificity")
        ax.axvline(best, color=GREY, ls="--", lw=0.8, label="selected epoch")
        ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("Epoch")
        if j == 0:
            ax.set_ylabel("Validation metric (window, thr 0.5)")
            ax.legend(loc="lower right")
    c.save(fig, "fig04_training_curves")


# --------------------------------------------------------------------------- 5. ROC / PR
def _scores(c: Ctx, split: str, system: str) -> np.ndarray:
    p = c.pred[split]
    if system == "cnn":
        return p["cnn_prob"].to_numpy()
    kind, name = system.split("_", 1)
    return p[f"{name}_score"].to_numpy() if kind == "snn" else c.gate_scores(split, name)


def fig_roc_pr(c: Ctx) -> None:
    y = c.pred["test"]["label"].to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    for s in c.systems():
        sc = _scores(c, "test", s)
        fpr, tpr, _ = roc_curve(y, sc)
        pr, rc, _ = precision_recall_curve(y, sc)
        auc, ap = c.res["test"][s]["window"]["auroc"], c.res["test"][s]["window"]["auprc"]
        ls = "--" if s.startswith("hybrid") else "-"
        a1.plot(np.maximum(fpr, 1e-5), tpr, color=c.color[s], ls=ls, label=f"{c.label(s)} (AUROC {auc:.3f})")
        a2.plot(rc, pr, color=c.color[s], ls=ls, label=f"{c.label(s)} (AP {ap:.3f})")
    a1.set_xscale("log")
    a1.set_xlim(1e-4, 1)
    a1.set_xlabel("False-positive rate (log scale)")
    a1.set_ylabel("True-positive rate (window sensitivity)")
    a1.set_title("ROC, test recordings (window level)")
    a1.plot([1e-4, 1], [1e-4, 1], color="#cccccc", lw=0.8)
    a1.legend(loc="lower right", fontsize=7)
    a2.set_xlabel("Recall")
    a2.set_ylabel("Precision")
    a2.set_ylim(0, 1.02)
    a2.set_title("Precision-recall, test recordings")
    a2.legend(loc="lower left", fontsize=7)
    fig.text(0.5, -0.04, "Hybrid curves use the CNN probability where the sentinel fired and 0 elsewhere.", ha="center", fontsize=7.5)
    c.save(fig, "fig05_roc_and_pr_curves")


# --------------------------------------------------------------------------- 6. confusion matrices
def fig_confusion(c: Ctx) -> None:
    sys_ = c.systems()
    fig, axs = plt.subplots(1, len(sys_), figsize=(3.1 * len(sys_), 3.4), squeeze=False, constrained_layout=True)
    for k, (ax, s) in enumerate(zip(axs[0], sys_)):
        w = c.res["test"][s]["window"]
        m = np.array([[w["tn"], w["fp"]], [w["fn"], w["tp"]]], float)
        norm = m / m.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(m[i, j]):,}\n({100 * norm[i, j]:.1f}%)", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["non-ictal", "ictal"])
        ax.set_yticks([0, 1], ["non-ictal", "ictal"])
        ax.set_xlabel("Predicted")
        if k == 0:
            ax.set_ylabel("True")
        else:
            ax.set_yticks([0, 1], ["", ""])
        ax.set_title(c.label(s), fontsize=8.5)
        ax.grid(False)
    fig.suptitle("Window-level confusion matrices, test recordings (row-normalised)")
    c.save(fig, "fig06_confusion_matrices")


# --------------------------------------------------------------------------- 7-9. threshold sweeps
def _sweeps(c: Ctx, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_csv(c.cfg.out / "threshold" / f"sweep_val_{name}.csv"), pd.read_csv(c.cfg.out / "threshold" / f"sweep_test_display_only_{name}.csv"))


def fig_threshold_sens(c: Ctx) -> None:
    fig, axs = plt.subplots(1, len(c.names), figsize=(4.6 * len(c.names), 3.6), squeeze=False)
    for ax, n in zip(axs[0], c.names):
        v, t = _sweeps(c, n)
        ax.plot(v.threshold, v.sentinel_event_sensitivity, color=VERM, label="sentinel alone, validation")
        ax.plot(v.threshold, v.hybrid_event_sensitivity, color=GREEN, label="hybrid, validation")
        ax.plot(t.threshold, t.sentinel_event_sensitivity, color=VERM, ls=":", label="sentinel alone, test (display only)")
        ax.plot(t.threshold, t.hybrid_event_sensitivity, color=GREEN, ls=":", label="hybrid, test (display only)")
        ax.axvline(c.thr[n]["threshold"], color="k", ls="--", lw=0.9, label=f"frozen threshold {c.thr[n]['threshold']:.3f}")
        ax.set_xlabel("Sentinel activation threshold (SNN seizure score)")
        ax.set_ylabel("Seizure-event sensitivity")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(c.short(n))
    axs[0, 0].legend(fontsize=7, loc="lower left")
    c.save(fig, "fig07_threshold_vs_event_sensitivity")


def fig_threshold_cnn(c: Ctx) -> None:
    fig, axs = plt.subplots(1, len(c.names), figsize=(4.6 * len(c.names), 3.6), squeeze=False)
    for ax, n in zip(axs[0], c.names):
        v, t = _sweeps(c, n)
        ax.plot(v.threshold, v.cnn_call_pct, color=BLUE, label="validation")
        ax.plot(t.threshold, t.cnn_call_pct, color=BLUE, ls=":", label="test (display only)")
        ax.axvline(c.thr[n]["threshold"], color="k", ls="--", lw=0.9, label="frozen threshold")
        ax.axhline(10, color=GREY, lw=0.8, ls="-.")
        ax.text(0.98, 11.5, "10% retained (90% eliminated)", fontsize=7, color=GREY, ha="right", transform=ax.get_yaxis_transform())
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Sentinel activation threshold (SNN seizure score)")
        ax.set_ylabel("CNN inference calls retained (% of decisions)")
        ax.set_title(c.short(n))
    axs[0, 0].legend(fontsize=7, loc="lower left")
    c.save(fig, "fig08_threshold_vs_cnn_activation")


def fig_tradeoff(c: Ctx) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    cnn_t = c.res["test"]["cnn"]
    for n in c.names:
        v, t = _sweeps(c, n)
        col = c.color[f"hybrid_{n}"]
        for ax, key in zip(axs, ("hybrid_event_sensitivity", "window_sensitivity", "hybrid_fa_per_hour")):
            ax.plot(v.cnn_reduction_pct, v[key], color=col, ls="--", alpha=0.6, label=f"{c.short(n)} validation")
            ax.plot(t.cnn_reduction_pct, t[key], color=col, label=f"{c.short(n)} test (display only)")
            h = c.res["test"][f"hybrid_{n}"]
            y = {"hybrid_event_sensitivity": h["event"]["event_sensitivity"], "window_sensitivity": h["window"]["sensitivity"], "hybrid_fa_per_hour": h["event"]["fa_per_hour"]}[key]
            ax.scatter([100 * (1 - h["cost"]["cnn_call_fraction"])], [y], marker="*", s=170, color=col, edgecolor="k", zorder=5)
    refs = (cnn_t["event"]["event_sensitivity"], cnn_t["window"]["sensitivity"], cnn_t["event"]["fa_per_hour"])
    titles = ("Seizure-event sensitivity", "Window-level sensitivity", "False alarms per hour")
    for ax, r, ttl in zip(axs, refs, titles):
        ax.axhline(r, color=BLUE, lw=1.0, ls="-.", label="CNN only (test)")
        ax.set_xlabel("CNN calls eliminated (%)")
        ax.set_ylabel(ttl)
        ax.set_xlim(-2, 102)
    axs[0].set_ylim(-0.05, 1.08)
    axs[1].set_ylim(0, 1.05)
    axs[0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Sensitivity vs computational reduction (stars = frozen operating points on test)", y=1.02)
    c.save(fig, "fig09_sensitivity_vs_computation_tradeoff")


# --------------------------------------------------------------------------- 10-11. cost bars
def fig_cnn_calls(c: Ctx) -> None:
    sys_ = ["cnn"] + [f"hybrid_{n}" for n in c.names]
    fig, ax = plt.subplots(figsize=(1.6 * len(sys_) + 2, 3.8))
    vals = [c.res["test"][s]["cost"]["cnn_calls"] for s in sys_]
    bars = ax.bar(range(len(sys_)), vals, color=[c.color[s] for s in sys_])
    base = vals[0]
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({100 * (1 - v / base):.1f}% fewer)" if v != base else f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(sys_)), [c.label(s).replace(" (", "\n(") for s in sys_], fontsize=8)
    ax.set_ylabel("CNN inference calls (test recordings)")
    ax.set_ylim(0, base * 1.2)
    ax.set_title("CNN inference calls over the test recordings")
    c.save(fig, "fig10_cnn_inference_counts")


def fig_ops(c: Ctx) -> None:
    sys_ = c.systems()
    fig, ax = plt.subplots(figsize=(1.5 * len(sys_) + 2, 4))
    macs = [c.res["test"][s]["cost"]["cnn_macs"] for s in sys_]
    sops = [c.res["test"][s]["cost"]["snn_sops"] for s in sys_]
    x = np.arange(len(sys_))
    ax.bar(x - 0.2, [max(m, 1) for m in macs], 0.4, color=BLUE, label="CNN multiply-accumulates (MACs)")
    ax.bar(x + 0.2, [max(s_, 1) for s_ in sops], 0.4, color=VERM, label="SNN synaptic operations (SOPs)")
    for xi, m, s_ in zip(x, macs, sops):
        if m:
            ax.text(xi - 0.2, m, f"{m:.1e}", ha="center", va="bottom", fontsize=7, rotation=90)
        if s_:
            ax.text(xi + 0.2, s_, f"{s_:.1e}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(1e5, max(max(macs), max(sops)) * 60)
    ax.set_xticks(x, [c.label(s).replace(" (", "\n(") for s in sys_], fontsize=8)
    ax.set_ylabel("Operations over the test recordings (log scale)")
    ax.set_title("Estimated computational operations (counts, not energy)")
    ax.legend(loc="upper right", fontsize=8)
    fig.text(0.5, -0.03, "A MAC and a SOP are different hardware operations; they are shown side by side and never summed into an energy figure.", ha="center", fontsize=7.5)
    c.save(fig, "fig11_operation_count_comparison")


# --------------------------------------------------------------------------- 12. timeline
def _envelope(x: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    k = max(1, len(x) // n_bins)
    m = len(x) // k * k
    r = x[:m].reshape(-1, k)
    return r.min(1), r.max(1)


def fig_timeline(c: Ctx, name: str, rec: str, onset: float, offset: float, zoom: bool) -> None:
    fs = c.cfg.preprocess.fs
    p = c.pred["test"]
    d = c.dec["test"]
    sel = (p.record == rec).to_numpy()
    n_samp = c.data.store.meta[rec]["n_samples"]
    t0, t1 = (max(0.0, onset - 300), min(n_samp / fs, offset + 240)) if zoom else (0.0, n_samp / fs)
    x = np.asarray(c.data.store.raw(rec)[0, int(t0 * fs) : int(t1 * fs)], dtype=np.float32)
    lo, hi = _envelope(x, 1800)
    te = np.linspace(t0, t1, len(lo)) / 60
    pp, dd = p[sel], d[sel]
    t_end = pp.t_end.to_numpy() / 60
    thr = c.thr[name]["threshold"]
    trig = pp[f"trigger_hybrid_{name}"].to_numpy(bool)
    hyb = pp[f"pred_hybrid_{name}"].to_numpy(bool)
    cnn_only = pp["pred_cnn"].to_numpy(bool)

    fig, axs = plt.subplots(6, 1, figsize=(10, 8.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 0.35, 1.3, 0.45, 0.45, 0.45]})
    for ax in axs:
        _shade(ax, onset, offset, 60)
    axs[0].fill_between(te, lo, hi, color="k", lw=0)
    axs[0].set_ylabel(f"EEG {CHANNELS[0]}\n(uV)")
    axs[0].set_title(f"Continuous hybrid operation, {rec} (test recording), sentinel {c.short(name)}" + (" - zoom" if zoom else ""))
    axs[1].set_yticks([])
    axs[1].set_ylabel("Ground\ntruth", rotation=0, labelpad=26, va="center")
    axs[1].fill_between([onset / 60, offset / 60], 0, 1, color=VERM, lw=0)
    axs[1].set_ylim(0, 1)
    axs[2].plot(t_end, pp[f"{name}_score"], color=VERM, lw=0.9, label="SNN seizure score")
    axs[2].axhline(thr, color="k", ls="--", lw=0.9, label=f"activation threshold ({thr:.3f})")
    axs[2].set_ylabel("SNN\nscore")
    axs[2].set_ylim(-0.02, 1.02)
    axs[2].legend(loc="upper left", ncol=2, fontsize=7)
    for ax, mask, col, lab in ((axs[3], trig, BLUE, "CNN\nactive"), (axs[4], hyb, GREEN, "Hybrid\nprediction"), (axs[5], cnn_only, GREY, "CNN-only\nprediction")):
        ax.set_yticks([])
        ax.set_ylim(0, 1)
        ax.set_ylabel(lab, rotation=0, labelpad=26, va="center")
        ax.grid(False)
        idx = np.flatnonzero(mask)
        if len(idx):
            ax.broken_barh([(pp.t_start.iloc[i] / 60, c.cfg.preprocess.win_s / 60) for i in idx], (0.1, 0.8), facecolors=col, alpha=0.75, lw=0)
    axs[1].grid(False)
    axs[-1].set_xlim(t0 / 60, t1 / 60)
    axs[-1].set_xlabel("Time in recording (min)")
    pct = 100 * trig.mean()
    axs[3].text(0.995, 0.5, f"CNN active for {trig.sum()} of {len(trig)} windows ({pct:.2f}%)", transform=axs[3].transAxes, ha="right", va="center", fontsize=7.5)
    fig.align_ylabels(axs)
    c.save(fig, f"fig12_system_timeline_{name}_{rec}{'_zoom' if zoom else ''}")


def make_all(cfg: Config, logger: logging.Logger) -> None:
    _style()
    c = Ctx(cfg, logger)
    fig_raw_eeg(c)
    fig_spike_encoding(c)
    fig_snn_raster(c)
    fig_training_curves(c)
    fig_roc_pr(c)
    fig_confusion(c)
    fig_threshold_sens(c)
    fig_threshold_cnn(c)
    fig_tradeoff(c)
    fig_cnn_calls(c)
    fig_ops(c)
    for r in [r for r in c.data.meta["records"] if r["split"] == "test" and r["seizures"]]:
        for n in c.names:
            on, off = r["seizures"][0]
            fig_timeline(c, n, r["name"], on, off, zoom=False)
            fig_timeline(c, n, r["name"], on, off, zoom=True)
