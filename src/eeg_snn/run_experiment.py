"""Run the whole NeuroMorph Experiment 1 pipeline with one command.

    python -m eeg_snn.run_experiment --config configs/exp1.yaml

Stages (each caches its outputs under ``out_dir`` and is skipped when they exist, unless forced):
    download verify preprocess sanity train_cnn train_snn score threshold evaluate plots report

    --stages train_cnn,train_snn_small   run only these (``train_snn_<name>`` trains one sentinel)
    --force  score,evaluate              recompute these even if cached
    --set    train_snn.epochs=5          override any config value
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config, ConfigError, load_config
from .costs import count_macs
from .data.dataset import Data, WindowDataset, load_data
from .data.download import DataError, download_patient, verify_dataset
from .data.preprocess import preprocess_patient
from .encoding import delta_encode
from .hybrid import choose_threshold, evaluate_system, hybrid_outputs, sweep_thresholds, threshold_grid
from .inference import cnn_window_probs, decisions_from_chunks, snn_window_scores, stream_snn
from .metrics import event_metrics, window_metrics
from .train import build_model, load_model, train_model
from .utils import load_json, pick_device, save_json, seed_everything, setup_logging

STAGES = ["download", "verify", "preprocess", "sanity", "train_cnn", "train_snn", "score", "threshold", "evaluate", "plots", "report"]


def _ckpt(cfg: Config, kind: str, name: str | None = None) -> Path:
    return cfg.out / ("cnn" if kind == "cnn" else f"snn_{name}") / "best.pt"


def _need(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {hint}")
    return path


# --------------------------------------------------------------------------- data stages
def stage_download(cfg: Config, logger) -> None:
    download_patient(cfg, logger)


def stage_verify(cfg: Config, logger) -> None:
    info = verify_dataset(cfg, logger)
    d = cfg.data
    per_split = {}
    for split, (lo, hi) in {"train": d.train_records, "val": d.val_records, "test": d.test_records}.items():
        recs = [k for k in info if lo <= int(k.split("_")[-1]) <= hi]
        per_split[split] = {"recordings": len(recs), "seizures": sum(len(info[k]["seizures"]) for k in recs)}
        logger.info("%-5s recordings %d seizures %d", split, len(recs), per_split[split]["seizures"])
    if d.expected_seizures:
        for split, want in d.expected_seizures.items():
            got = per_split[split]["seizures"]
            if got != want:
                raise DataError(f"{split} split has {got} seizures but {want} were expected; check data.*_records or data.expected_seizures")
    save_json({"per_split": per_split, "recordings": info}, cfg.out / "verification.json")


def stage_preprocess(cfg: Config, logger, force: bool) -> None:
    preprocess_patient(cfg, logger, force=force)


def stage_sanity(cfg: Config, logger) -> None:
    """Checks that must pass before any model is trained."""
    data = load_data(cfg)
    meta = data.meta
    report: dict = {}
    splits = meta["splits"]
    seen: dict[str, str] = {}
    for s, names in splits.items():
        for n in names:
            assert n not in seen, f"LEAKAGE: {n} in {seen[n]} and {s}"
            seen[n] = s
    norm = np.load(cfg.cache_root() / "norm.npz")
    assert sorted(norm["fit_on"].tolist()) == sorted(splits["train"]), "normalisation must be fit on train recordings only"
    assert np.isfinite(norm["mean"]).all() and (norm["std"] > 0).all()
    assert meta["causal"], "preprocessing must be causal"
    report["normalisation_fit_on"] = norm["fit_on"].tolist()
    report["channel_std_uV"] = [round(float(v), 2) for v in norm["std"]]

    out = cfg.out / "window_tables"
    out.mkdir(parents=True, exist_ok=True)
    for s, df in data.tables.items():
        df.to_csv(out / f"{s}.csv", index=False)
        n_seiz = sum(len(r["seizures"]) for r in meta["records"] if r["split"] == s)
        report[s] = {
            "recordings": len(splits[s]), "seizures": n_seiz, "windows": len(df), "ictal_windows": int(df["label"].sum()),
            "ictal_pct": round(100 * float(df["label"].mean()), 3), "hours": round(len(df) * cfg.preprocess.stride_s / 3600, 2),
        }
        logger.info("%-5s %s", s, report[s])
        assert (df.groupby("record")["t_end"].max() <= pd.Series({r["name"]: r["n_samples"] / cfg.preprocess.fs for r in meta["records"]})[df["record"].unique()]).all()
        assert (df.loc[df.label == 1, "overlap_frac"] >= cfg.preprocess.min_overlap - 1e-9).all()
    if cfg.data.expected_seizures:
        for s, want in cfg.data.expected_seizures.items():
            assert report[s]["seizures"] == want, f"{s}: {report[s]['seizures']} seizures, expected {want}"
    for s in ("train", "val", "test"):
        assert report[s]["ictal_windows"] > 0, f"{s} split has no ictal windows"

    # event-density check: seizure windows should carry more delta events than background
    ds = WindowDataset(data.store, data.tables["train"], cfg)
    rng = np.random.default_rng(cfg.seed)
    pos = rng.choice(np.flatnonzero(ds.labels == 1), size=min(40, int(ds.labels.sum())), replace=False)
    neg = rng.choice(np.flatnonzero(ds.labels == 0), size=40, replace=False)
    dens = {}
    for name, sc in cfg.snns.items():
        for tag, ids in (("ictal", pos), ("interictal", neg)):
            x = torch.stack([ds[int(i)][0] for i in ids])
            spikes = delta_encode(x, sc.enc_threshold)
            dens[f"{name}_{tag}_events_per_sample_per_channel"] = round(float(spikes.sum() / (spikes.shape[0] * spikes.shape[1] * spikes.shape[3])), 4)
    report["delta_event_density"] = dens
    logger.info("delta event density: %s", dens)
    save_json(report, cfg.out / "sanity.json")
    logger.info("sanity checks passed")


# --------------------------------------------------------------------------- training
def stage_train_cnn(cfg: Config, logger) -> None:
    data = load_data(cfg)
    dev = pick_device(cfg.device_cnn)
    seed_everything(cfg.seed)
    model = build_model("cnn", cfg)
    train_model("cnn", model, "cnn", cfg, cfg.train_cnn, data, dev, cfg.out / "cnn", logger)


def stage_train_snn(cfg: Config, logger, name: str) -> None:
    data = load_data(cfg)
    dev = pick_device(cfg.device_snn)
    seed_everything(cfg.seed)
    model = build_model("snn", cfg, name)
    train_model("snn", model, name, cfg, cfg.train_snn, data, dev, cfg.out / f"snn_{name}", logger)


# --------------------------------------------------------------------------- scoring
def _macs(cfg: Config) -> int:
    return count_macs(build_model("cnn", cfg), (18, cfg.win))


def stage_score(cfg: Config, logger) -> None:
    """Score validation + test chronologically: CNN on every window, SNN as a persistent-state stream."""
    data = load_data(cfg)
    dev_cnn, dev_snn = pick_device(cfg.device_cnn), pick_device(cfg.device_snn)
    cnn = load_model("cnn", _need(_ckpt(cfg, "cnn"), "Run stage train_cnn."), cfg, device=dev_cnn)
    snns = {n: load_model("snn", _need(_ckpt(cfg, "snn", n), f"Run stage train_snn_{n}."), cfg, n, dev_snn) for n in cfg.snns}
    out = cfg.out / "scores"
    out.mkdir(parents=True, exist_ok=True)
    stream_costs: dict = {}
    for split in ("val", "test"):
        df = data.tables[split].copy()
        names = list(df["record"].unique())
        t0 = time.time()
        df["cnn_prob"] = cnn_window_probs(cnn, WindowDataset(data.store, df, cfg), dev_cnn, desc=f"cnn {split}")
        logger.info("[%s] CNN scored %d windows in %.0fs", split, len(df), time.time() - t0)
        stream_costs[split] = {}
        for name, model in snns.items():
            t0 = time.time()
            chunks = stream_snn(model, data.store, names, cfg, device=dev_snn)
            logger.info("[%s] SNN-%s streamed %d recordings in %.0fs", split, name, len(names), time.time() - t0)
            np.savez_compressed(out / f"chunks_{split}_{name}.npz", **{f"{r}__{k}": v for r, c in chunks.items() for k, v in c.items()})
            parts = []
            for r in names:
                d = decisions_from_chunks(chunks[r], cfg, model.cfg.logit_scale)
                assert len(d["score"]) == int((df["record"] == r).sum()), f"decision/window mismatch for {r}"
                parts.append(d)
            df[f"{name}_score"] = np.concatenate([p["score"] for p in parts])
            oc = np.concatenate([p["out_counts"] for p in parts])
            df[f"{name}_out_nonictal"], df[f"{name}_out_ictal"] = oc[:, 0], oc[:, 1]
            n_steps = sum(len(c["in_events"]) for c in chunks.values()) * cfg.chunk
            in_ev = float(sum(c["in_events"].sum() for c in chunks.values()))
            hid = np.sum([c["hidden_counts"].sum(0) for c in chunks.values()], axis=0) if model.fcs else np.zeros(0)
            out_sp = np.sum([c["out_counts"].sum(0) for c in chunks.values()], axis=0)
            stream_costs[split][name] = {
                "steps": n_steps,
                "seconds": n_steps / cfg.preprocess.fs,
                "sop_total": float(sum(c["sops"].sum() for c in chunks.values())),
                "input_event_density": in_ev / (n_steps * model.in_features),
                "hidden_rates": [float(h / (n_steps * s)) for h, s in zip(hid, model.sizes[1:-1])],
                "output_rates": [float(o / n_steps) for o in out_sp],
                "input_events_total": in_ev,
            }
            logger.info("[%s] SNN-%s costs %s", split, name, stream_costs[split][name])
        df.to_csv(out / f"{split}_decisions.csv", index=False)
    save_json(stream_costs, out / "stream_costs.json")
    _check_stream_vs_window(cfg, logger, data, snns, dev_snn)


def _check_stream_vs_window(cfg: Config, logger, data: Data, snns: dict, dev) -> None:
    """Sanity check: persistent-state streaming scores ~ independent-window scores (it should be close, not identical)."""
    df = pd.read_csv(cfg.out / "scores" / "val_decisions.csv")
    rec = df.loc[df.label == 1, "record"].iloc[0]
    sub = df[df.record == rec]
    pos = np.flatnonzero(sub.label.to_numpy() == 1)
    rng = np.random.default_rng(cfg.seed)
    pick = np.unique(np.concatenate([pos[:: max(1, len(pos) // 12)], rng.choice(len(sub), 24, replace=False)]))
    tab = sub.iloc[pick][["record", "start", "t_start", "t_end", "overlap_frac", "label"]].reset_index(drop=True)
    ds = WindowDataset(data.store, tab, cfg)
    rep = {}
    for name, model in snns.items():
        w = snn_window_scores(model, ds, model.cfg.enc_threshold, desc=f"window-check {name}")["score"]
        s = sub.iloc[pick][f"{name}_score"].to_numpy()
        rep[name] = {
            "n": len(pick), "pearson_r": float(np.corrcoef(w, s)[0, 1]) if w.std() > 0 and s.std() > 0 else float("nan"),
            "mean_abs_diff": float(np.abs(w - s).mean()), "decision_agreement_at_0.5": float(((w >= 0.5) == (s >= 0.5)).mean()),
        }
        logger.info("stream-vs-window agreement SNN-%s: %s", name, rep[name])
    save_json(rep, cfg.out / "scores" / "stream_vs_window_check.json")


# --------------------------------------------------------------------------- thresholds + evaluation
def _load_scores(cfg: Config, split: str) -> pd.DataFrame:
    return pd.read_csv(_need(cfg.out / "scores" / f"{split}_decisions.csv", "Run stage score."))


def stage_threshold(cfg: Config, logger) -> None:
    """Sentinel threshold sweep on VALIDATION recordings only; the chosen threshold is then frozen."""
    meta = load_json(cfg.cache_root() / "meta.json")
    val = _load_scores(cfg, "val")
    costs = load_json(cfg.out / "scores" / "stream_costs.json")["val"]
    macs = _macs(cfg)
    e = cfg.eval
    cnn_pred = val["cnn_prob"].to_numpy() >= e.cnn_threshold
    cnn_ev = event_metrics(
        {r: (g["t_end"].to_numpy(), cnn_pred[g.index]) for r, g in val.groupby("record", sort=False)},
        {r["name"]: [tuple(s) for s in r["seizures"]] for r in meta["records"]}, cfg.preprocess.stride_s, e.event_tolerance_s, e.merge_gap_s,
    )
    required = cnn_ev["event_sensitivity"] if e.required_event_sensitivity is None else min(e.required_event_sensitivity, cnn_ev["event_sensitivity"])
    if e.required_event_sensitivity is not None and e.required_event_sensitivity > cnn_ev["event_sensitivity"]:
        logger.warning("required sensitivity %.2f exceeds CNN-only val sensitivity %.2f; using the latter", e.required_event_sensitivity, cnn_ev["event_sensitivity"])
    cnn_win = window_metrics(val["label"].to_numpy(), cnn_pred, val["cnn_prob"].to_numpy())
    logger.info("validation CNN-only event sensitivity %.2f (%d/%d), window sensitivity %.3f, latency %.1fs -> required hybrid event sensitivity %.2f",
                cnn_ev["event_sensitivity"], cnn_ev["n_detected"], cnn_ev["n_seizures"], cnn_win["sensitivity"], cnn_ev["latency_mean_s"], required)
    out = cfg.out / "threshold"
    out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for name in cfg.snns:
        scores = val[f"{name}_score"].to_numpy()
        sweep = sweep_thresholds(val, val["cnn_prob"].to_numpy(), scores, meta, cfg, threshold_grid(scores, e.n_thresholds), costs[name]["sop_total"], macs)
        sweep.to_csv(out / f"sweep_val_{name}.csv", index=False)
        min_win = None if e.window_sensitivity_retention is None else e.window_sensitivity_retention * cnn_win["sensitivity"]
        max_lat = None if e.max_extra_latency_s is None else cnn_ev["latency_mean_s"] + e.max_extra_latency_s
        best = choose_threshold(sweep, required, min_win, max_lat)
        literal = choose_threshold(sweep, required)  # the unconstrained "event sensitivity only" rule, reported for transparency
        chosen[name] = {"threshold": best["threshold"], "required_event_sensitivity": required, "min_window_sensitivity": min_win,
                        "max_latency_s": max_lat, "val_at_threshold": best, "event_only_rule": {"threshold": literal["threshold"], "val_at_threshold": literal}}
        logger.info("SNN-%s frozen activation threshold %.4f -> %.2f%% CNN calls (val hybrid event sens %.2f, window sens %.3f, FA/h %.2f)",
                    name, best["threshold"], best["cnn_call_pct"], best["hybrid_event_sensitivity"], best["window_sensitivity"], best["hybrid_fa_per_hour"])
        logger.info("SNN-%s literal event-only rule would give threshold %.4f -> %.2f%% CNN calls (degenerate: 1 validation seizure)",
                    name, literal["threshold"], literal["cnn_call_pct"])
    save_json({"frozen_on": "validation recordings only", "thresholds": chosen, "val_cnn_only_event": cnn_ev}, cfg.out / "threshold.json")


def stage_evaluate(cfg: Config, logger) -> None:
    """Evaluate Systems A/B/C on validation and (with the frozen threshold) test."""
    meta = load_json(cfg.cache_root() / "meta.json")
    frozen = load_json(_need(cfg.out / "threshold.json", "Run stage threshold."))["thresholds"]
    costs = load_json(cfg.out / "scores" / "stream_costs.json")
    macs = _macs(cfg)
    e = cfg.eval
    results: dict = {"macs_per_cnn_call": macs, "frozen_thresholds": {n: v["threshold"] for n, v in frozen.items()}}
    for split in ("val", "test"):
        df = _load_scores(cfg, split)
        res: dict = {}
        cnn_prob = df["cnn_prob"].to_numpy()
        res["cnn"] = evaluate_system(df, cnn_prob >= e.cnn_threshold, cnn_prob, meta, cfg, len(df), 0.0, macs)
        pred_out = df[["record", "t_start", "t_end", "label", "overlap_frac", "cnn_prob"]].copy()
        pred_out["pred_cnn"] = cnn_prob >= e.cnn_threshold
        for name in cfg.snns:
            sc = df[f"{name}_score"].to_numpy()
            sop = costs[split][name]["sop_total"]
            res[f"snn_{name}"] = evaluate_system(df, sc >= e.snn_only_threshold, sc, meta, cfg, 0, sop, macs)
            h = hybrid_outputs(cnn_prob, sc, frozen[name]["threshold"], e.cnn_threshold)
            res[f"hybrid_{name}"] = evaluate_system(df, h["pred"], h["score"], meta, cfg, int(h["trigger"].sum()), sop, macs)
            res[f"snn_{name}"]["stream"] = res[f"hybrid_{name}"]["stream"] = costs[split][name]
            pred_out[f"{name}_score"], pred_out[f"pred_snn_{name}"] = sc, sc >= e.snn_only_threshold
            pred_out[f"trigger_hybrid_{name}"], pred_out[f"pred_hybrid_{name}"] = h["trigger"], h["pred"]
            # transparency: the literal event-sensitivity-only threshold (degenerate with one validation seizure)
            lit = hybrid_outputs(cnn_prob, sc, frozen[name]["event_only_rule"]["threshold"], e.cnn_threshold)
            res.setdefault("extra", {})[f"hybrid_{name}_event_only_rule"] = evaluate_system(
                df, lit["pred"], lit["score"], meta, cfg, int(lit["trigger"].sum()), sop, macs)
        results[split] = res
        pred_out.to_csv(cfg.out / f"predictions_{split}.csv", index=False)
        # sweep on the evaluation split for DISPLAY ONLY (never used to choose anything)
        if split == "test":
            for name in cfg.snns:
                sc = df[f"{name}_score"].to_numpy()
                sweep_thresholds(df, cnn_prob, sc, meta, cfg, threshold_grid(sc, e.n_thresholds), costs[split][name]["sop_total"], macs).to_csv(
                    cfg.out / "threshold" / f"sweep_test_display_only_{name}.csv", index=False)
    info = {"cnn": {"params": build_model("cnn", cfg).n_params(), "macs_per_call": macs}}
    for name in cfg.snns:
        m = build_model("snn", cfg, name)
        info[f"snn_{name}"] = {"params": m.n_params(), "neurons": m.n_neurons(), "synapses": m.n_synapses(), "layer_sizes": m.sizes}
    results["models"] = info
    save_json(results, cfg.out / "results.json")
    for split in ("val", "test"):
        flat = {k: v for k, v in results[split].items() if k != "extra"} | results[split].get("extra", {})
        for sysname, r in flat.items():
            logger.info("[%s] %-14s event %d/%d  FA/h %.2f  lat %.1fs  AUROC %.3f  CNN calls %d (%.1f%%)", split, sysname,
                        r["event"]["n_detected"], r["event"]["n_seizures"], r["event"]["fa_per_hour"], r["event"]["latency_mean_s"],
                        r["window"]["auroc"], r["cost"]["cnn_calls"], 100 * r["cost"]["cnn_call_fraction"])


def stage_plots(cfg: Config, logger) -> None:
    from .plots import make_all

    make_all(cfg, logger)


def stage_report(cfg: Config, logger) -> None:
    from .report import make_report

    make_report(cfg, logger)


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp1.yaml")
    ap.add_argument("--stages", default="all", help="comma-separated stage names, or 'all'")
    ap.add_argument("--force", default="", help="comma-separated stages to recompute even if cached")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override a config value (repeatable)")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    logger = setup_logging(cfg.out)
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    seed_everything(cfg.seed)
    save_json(cfg.to_dict(), cfg.out / "config_resolved.json")

    wanted = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    force = {s.strip() for s in args.force.split(",") if s.strip()}
    for s in wanted:
        if s not in STAGES and not s.startswith("train_snn_"):
            print(f"unknown stage '{s}'. Valid: {', '.join(STAGES)}, train_snn_<name>", file=sys.stderr)
            return 2

    def cached(stage: str, *paths: Path) -> bool:
        return stage not in force and all(p.exists() for p in paths)

    try:
        for stage in wanted:
            logger.info("=== stage: %s ===", stage)
            if stage == "download":
                stage_download(cfg, logger)
            elif stage == "verify":
                stage_verify(cfg, logger)
            elif stage == "preprocess":
                stage_preprocess(cfg, logger, "preprocess" in force)
            elif stage == "sanity":
                stage_sanity(cfg, logger)
            elif stage == "train_cnn":
                if cached(stage, _ckpt(cfg, "cnn")):
                    logger.info("cached: %s", _ckpt(cfg, "cnn"))
                else:
                    stage_train_cnn(cfg, logger)
            elif stage == "train_snn" or stage.startswith("train_snn_"):
                for name in (cfg.snns if stage == "train_snn" else [stage[len("train_snn_"):]]):
                    if cached(stage, _ckpt(cfg, "snn", name)) and "train_snn" not in force:
                        logger.info("cached: %s", _ckpt(cfg, "snn", name))
                    else:
                        stage_train_snn(cfg, logger, name)
            elif stage == "score":
                if cached(stage, cfg.out / "scores" / "test_decisions.csv", cfg.out / "scores" / "stream_costs.json"):
                    logger.info("cached scores")
                else:
                    stage_score(cfg, logger)
            elif stage == "threshold":
                stage_threshold(cfg, logger)
            elif stage == "evaluate":
                stage_evaluate(cfg, logger)
            elif stage == "plots":
                stage_plots(cfg, logger)
            elif stage == "report":
                stage_report(cfg, logger)
    except (DataError, FileNotFoundError, AssertionError, ValueError, KeyError) as e:
        logger.error("stage failed: %s: %s", type(e).__name__, e)
        return 1
    logger.info("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
