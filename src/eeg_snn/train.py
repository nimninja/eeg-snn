"""Training / evaluation entry point (written but NOT run yet).

    python -m eeg_snn.preprocess --data_root data/chb-mit --patient chb01
    python -m eeg_snn.train --patient chb01 --arch fc

Patient-specific, leave-one-seizure-record-out: one seizure record (plus a few
seizure-free ones) is held out for testing; everything else trains.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config, add_args, from_args
from .data.dataset import CHBMITWindows, load_meta, split_records
from .encoding import encode_batch
from .models import build_model


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    meta = load_meta(cfg.cache_dir, cfg.patient)
    train_recs, test_recs = split_records(meta, cfg.test_seizure_idx, cfg.n_test_interictal_records, cfg.seed)
    common = dict(win_s=cfg.win_s, stride_s=cfg.stride_s, min_overlap=cfg.min_overlap)
    train = CHBMITWindows(cfg.cache_dir, cfg.patient, train_recs, interictal_ratio=cfg.interictal_ratio, seed=cfg.seed, **common)
    test = CHBMITWindows(cfg.cache_dir, cfg.patient, test_recs, interictal_ratio=None, **common)
    return (
        DataLoader(train, batch_size=cfg.batch_size, shuffle=True, num_workers=0),
        DataLoader(test, batch_size=cfg.batch_size, shuffle=False, num_workers=0),
    )


@torch.no_grad()
def evaluate(model, loader, cfg: Config, device) -> dict[str, float]:
    model.eval()
    y_true, score = [], []
    for x, y in loader:
        logits = model(encode_batch(x.to(device), cfg))
        score.append(torch.softmax(logits, dim=1)[:, 1].cpu())
        y_true.append(y)
    y_true, score = torch.cat(y_true).numpy(), torch.cat(score).numpy()
    pred = score >= 0.5
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return {
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "auc": float(roc_auc_score(y_true, score)) if len(set(y_true)) > 1 else float("nan"),
        "firing_rates": [round(r, 4) for r in model.last_rates],
    }


def main(cfg: Config) -> None:
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    train_loader, test_loader = make_loaders(cfg)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    labels = train_loader.dataset.labels
    weights = torch.tensor([1.0, max((labels == 0).sum() / max((labels == 1).sum(), 1), 1.0)], device=device)

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(encode_batch(x, cfg)), y, weight=weights)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y)
        print(f"epoch {epoch}: loss {total / len(train_loader.dataset):.4f}  {evaluate(model, test_loader, cfg, device)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_args(parser)
    main(from_args(parser.parse_args()))
