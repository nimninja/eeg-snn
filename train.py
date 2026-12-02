"""Train one model:  python train.py --model delta   (or: --model direct). The test set is never read."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Subset

from data import Windows
from models import HIDDEN, build_model

LR = 1e-3
BATCH = 64
MAX_EPOCHS = 30
PATIENCE = 15           # stop after this many epochs without a better validation AUPRC
RUN = "readout_p15"      # name added to checkpoint and log files, so earlier runs are kept
NEG_PER_POS = 3         # non-seizure windows per seizure window, redrawn every epoch
SEED = 0


def training_indices(labels, rng):
    """Every seizure window plus a fresh random set of non-seizure windows, shuffled."""
    positives = np.flatnonzero(labels == 1)
    negatives = rng.choice(np.flatnonzero(labels == 0), NEG_PER_POS * len(positives), replace=False)
    return rng.permutation(np.concatenate([positives, negatives])).tolist()


def metrics(labels, scores):
    """Window-level metrics. Predict seizure when the seizure score is higher."""
    predicted = scores[:, 1] > scores[:, 0]
    actual = labels == 1
    tp, fp = np.sum(predicted & actual), np.sum(predicted & ~actual)
    fn, tn = np.sum(~predicted & actual), np.sum(~predicted & ~actual)
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "auprc": average_precision_score(actual, scores[:, 1] - scores[:, 0]) if actual.any() else float("nan"),
    }


def show(title, m):
    print(f"{title:>8} | " + " | ".join(f"{name} {value:.3f}" for name, value in m.items()), flush=True)


@torch.no_grad()
def evaluate(model, data):
    """Loss and scores over every window of `data`, with its natural class imbalance."""
    model.eval()
    scores = torch.cat([model(x) for x, _ in DataLoader(data, batch_size=256)])
    return F.cross_entropy(scores, torch.from_numpy(data.labels)).item(), scores.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["delta", "direct"], required=True)
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--rescale", action="store_true", help="divide inputs by the causal running amplitude")
    args = parser.parse_args()
    name, hidden = args.model, args.hidden
    run = RUN + ("" if hidden == HIDDEN else f"_h{hidden}") + ("_rescale" if args.rescale else "")

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train, val = Windows("train", args.rescale), Windows("val", args.rescale)
    print(f"train {len(train)} windows ({train.labels.sum()} seizure), val {len(val)} windows ({val.labels.sum()} seizure)")

    model = build_model(name, hidden, args.rescale)
    print(f"{name} model, {hidden} hidden neurons, rescaled inputs: {args.rescale}")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    checkpoint = Path("checkpoints") / f"{name}_{run}.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    best_auprc, waited = -1.0, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        loader = DataLoader(Subset(train, training_indices(train.labels, rng)), batch_size=BATCH)
        total, seen = 0.0, 0
        for x, y in loader:
            loss = F.cross_entropy(model(x), y)      # cross-entropy on the readout scores
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, seen = total + loss.item() * len(y), seen + len(y)

        val_loss, scores = evaluate(model, val)
        val_metrics = metrics(val.labels, scores)
        print(f"epoch {epoch}: train loss {total / seen:.4f}, val loss {val_loss:.4f}")
        show("val", val_metrics)

        if val_metrics["auprc"] > best_auprc:
            best_auprc, waited = val_metrics["auprc"], 0
            torch.save(model.state_dict(), checkpoint)
        else:
            waited += 1
            if waited == PATIENCE:
                break

    model.load_state_dict(torch.load(checkpoint))
    _, scores = evaluate(model, val)
    print(f"\nbest {name} model (saved to {checkpoint}), validation set:")
    show("overall", metrics(val.labels, scores))
    for subject in np.unique(val.subjects):
        mask = val.subjects == subject
        show(subject, metrics(val.labels[mask], scores[mask]))


if __name__ == "__main__":
    main()
