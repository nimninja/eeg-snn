"""Training for the CNN and the SNN sentinels (same loop, different forward).

Each epoch trains on all ictal windows plus ``neg_per_pos`` x as many freshly drawn interictal
windows (balanced-ish sampling) with a class-weighted loss, with random start jitter. Validation
always uses every validation window, preserving the true class distribution. The checkpoint with the
best validation metric is kept; the test recordings are never touched here.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .config import Config, TrainCfg
from .data.dataset import Data, WindowDataset, epoch_indices
from .encoding import delta_encode
from .metrics import window_metrics
from .models import SentinelSNN, SeizureCNN
from .utils import save_json


def build_model(kind: str, cfg: Config, name: str | None = None) -> torch.nn.Module:
    if kind == "cnn":
        return SeizureCNN(cfg.cnn)
    if name not in cfg.snns:
        raise KeyError(f"unknown SNN '{name}'; configured: {sorted(cfg.snns)}")
    return SentinelSNN(cfg.snns[name])


def load_model(kind: str, path: Path, cfg: Config, name: str | None = None, device: str | torch.device = "cpu") -> torch.nn.Module:
    if not Path(path).exists():
        raise FileNotFoundError(f"checkpoint not found: {path}. Run the corresponding training stage first.")
    model = build_model(kind, cfg, name)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def forward_logits(kind: str, model, x: torch.Tensor, enc_threshold: float | None):
    """Return (logits, aux). aux is None for the CNN."""
    if kind == "cnn":
        return model(x), None
    return model(delta_encode(x, enc_threshold))


@torch.no_grad()
def evaluate_windows(kind: str, model, ds: WindowDataset, device, enc_threshold: float | None, batch_size: int, desc: str = "val") -> dict:
    """Loss and window metrics (decision threshold 0.5) over a full split."""
    model.eval()
    logits, hid = [], []
    for x, _ in tqdm(DataLoader(ds, batch_size=batch_size, shuffle=False), desc=desc, leave=False):
        lg, aux = forward_logits(kind, model, x.to(device), enc_threshold)
        logits.append(lg.cpu())
        if aux is not None and aux["hidden_counts"]:
            hid.append(torch.stack(aux["hidden_counts"], 1).cpu())
    lg = torch.cat(logits)
    y = torch.from_numpy(ds.labels).long()
    score = torch.softmax(lg, 1)[:, 1].numpy()
    out = {"loss": float(F.cross_entropy(lg, y)), "score": score}
    out.update(window_metrics(ds.labels, score >= 0.5, score))
    if hid:
        h = torch.cat(hid)
        T = ds.win
        out["rates"] = [float(h[:, l].mean() / (T * model.sizes[l + 1])) for l in range(h.shape[1])]
    return out


def train_model(
    kind: str, model: torch.nn.Module, name: str, cfg: Config, tcfg: TrainCfg, data: Data, device: torch.device,
    out_dir: Path, logger: logging.Logger,
) -> dict:
    """Train ``model`` and write best.pt / last.pt / history.json to ``out_dir``. Returns the history."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snn_cfg = cfg.snns[name] if kind == "snn" else None
    enc_thr = snn_cfg.enc_threshold if snn_cfg else None
    rate_reg = snn_cfg.rate_reg if snn_cfg else 0.0

    train_ds = WindowDataset(data.store, data.tables["train"], cfg, jitter_s=tcfg.jitter_s, seed=cfg.seed)
    val_ds = WindowDataset(data.store, data.tables["val"], cfg)
    n_pos = int((train_ds.labels == 1).sum())
    logger.info("[%s] train windows %d (ictal %d) | val windows %d (ictal %d) | params %d | device %s",
                name, len(train_ds), n_pos, len(val_ds), int(val_ds.labels.sum()), sum(p.numel() for p in model.parameters()), device)
    if n_pos == 0 or val_ds.labels.sum() == 0:
        raise ValueError("training or validation split contains no ictal windows; check the split ranges")

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg.epochs)
    class_w = torch.tensor([1.0, tcfg.pos_weight], device=device)
    rng = np.random.default_rng(cfg.seed)

    history: list[dict] = []
    best, best_epoch = -np.inf, 0
    for epoch in range(1, tcfg.epochs + 1):
        t0 = time.time()
        model.train()
        idx = epoch_indices(train_ds.labels, tcfg.neg_per_pos, rng)
        loader = DataLoader(Subset(train_ds, idx.tolist()), batch_size=tcfg.batch_size, shuffle=False)
        tot, n, correct, rates = 0.0, 0, 0, []
        for x, y in tqdm(loader, desc=f"[{name}] epoch {epoch}/{tcfg.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            logits, aux = forward_logits(kind, model, x, enc_thr)
            loss = F.cross_entropy(logits, y, weight=class_w)
            if aux is not None:
                loss = loss + rate_reg * aux["rate_penalty"]
                if aux["hidden_counts"]:
                    rates.append([float(c.mean() / (x.shape[-1] * s)) for c, s in zip(aux["hidden_counts"], model.sizes[1:-1])])
            opt.zero_grad()
            loss.backward()
            if tcfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            tot += float(loss) * len(y)
            n += len(y)
            correct += int((logits.argmax(1) == y).sum())
        sched.step()
        row = {"epoch": epoch, "train_loss": tot / n, "train_acc": correct / n, "lr": sched.get_last_lr()[0]}
        if rates:
            row["train_rates"] = np.mean(rates, axis=0).tolist()

        if epoch % tcfg.val_every == 0 or epoch == tcfg.epochs:
            v = evaluate_windows(kind, model, val_ds, device, enc_thr, tcfg.batch_size * 2)
            for k in ("loss", "auroc", "auprc", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy"):
                row[f"val_{k}"] = v[k]
            if "rates" in v:
                row["val_rates"] = v["rates"]
            metric = v.get(tcfg.select_metric, float("nan"))
            if tcfg.select_metric == "loss":  # lower is better; keep "higher metric wins" below
                metric = -metric
            elif np.isnan(metric):
                metric = -v["loss"]
            if metric > best:
                best, best_epoch = metric, epoch
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "metric": metric, "kind": kind, "name": name}, out_dir / "best.pt")
        row["seconds"] = time.time() - t0
        history.append(row)
        logger.info("[%s] ep %02d | loss %.4f acc %.3f | val loss %s auroc %s sens %s spec %s | %.0fs",
                    name, epoch, row["train_loss"], row["train_acc"],
                    *(f"{row[k]:.4f}" if k in row else "  -   " for k in ("val_loss", "val_auroc", "val_sensitivity", "val_specificity")),
                    row["seconds"])
        save_json(history, out_dir / "history.json")
        torch.save({"state_dict": model.state_dict(), "epoch": epoch, "kind": kind, "name": name}, out_dir / "last.pt")
        if epoch - best_epoch >= tcfg.patience:
            logger.info("[%s] early stop at epoch %d (best epoch %d, %s=%.4f)", name, epoch, best_epoch, tcfg.select_metric, best)
            break
    logger.info("[%s] best checkpoint: epoch %d, val %s=%.4f", name, best_epoch, tcfg.select_metric, best)
    save_json({"best_epoch": best_epoch, "best_metric": best, "select_metric": tcfg.select_metric}, out_dir / "best.json")
    return {"history": history, "best_epoch": best_epoch}
