"""Scoring: CNN on windows, SNN on independent windows, and SNN in continuous causal streaming.

Streaming replay feeds each recording to the SNN chronologically in decision-interval chunks.
Neuron state and the delta-encoder reference persist across chunks, so every sample is processed
exactly once (no reprocessing of overlapping samples) and no future sample is ever visible.
The seizure score at a decision is computed from the output spikes of the last ``win`` samples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data.dataset import RecordStore, WindowDataset
from .encoding import delta_encode, delta_encode_stateful
from .models import SentinelSNN


def snn_score(out_counts: np.ndarray, n_steps: int, logit_scale: float) -> np.ndarray:
    """Seizure score in (0, 1) from output spike counts (..., 2) over ``n_steps`` samples."""
    rate = out_counts / n_steps
    return 1.0 / (1.0 + np.exp(-logit_scale * (rate[..., 1] - rate[..., 0])))


@torch.no_grad()
def cnn_window_probs(model, ds: WindowDataset, device: torch.device, batch_size: int = 256, desc: str = "cnn") -> np.ndarray:
    model.eval().to(device)
    probs = []
    for x, _ in tqdm(DataLoader(ds, batch_size=batch_size, shuffle=False), desc=desc, leave=False):
        probs.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu())
    return torch.cat(probs).numpy() if probs else np.zeros(0)


@torch.no_grad()
def snn_window_scores(model: SentinelSNN, ds: WindowDataset, enc_threshold: float, batch_size: int = 64, desc: str = "snn") -> dict[str, np.ndarray]:
    """Score independent windows (state reset per window). Returns score, out_counts, sops, firing rates."""
    model.eval()
    out_counts, sops, in_ev, hid = [], [], [], []
    for x, _ in tqdm(DataLoader(ds, batch_size=batch_size, shuffle=False), desc=desc, leave=False):
        _, aux = model(delta_encode(x, enc_threshold))
        out_counts.append(aux["out_counts"])
        in_ev.append(aux["in_events"])
        hid.append(torch.stack(aux["hidden_counts"], 1) if aux["hidden_counts"] else torch.zeros(len(x), 0))
        sops.append(model.synaptic_ops(aux["in_events"], aux["hidden_counts"]))
    oc = torch.cat(out_counts).numpy()
    return {
        "score": snn_score(oc, ds.win, model.cfg.logit_scale),
        "out_counts": oc,
        "in_events": torch.cat(in_ev).numpy(),
        "hidden_counts": torch.cat(hid).numpy(),
        "sops": torch.cat(sops).numpy(),
    }


@torch.no_grad()
def stream_snn(
    model: SentinelSNN, store: RecordStore, names: list[str], cfg: Config, batch: int | None = None, device: str | torch.device = "cpu"
) -> dict[str, dict[str, np.ndarray]]:
    """Chronologically replay whole recordings through the SNN with persistent state.

    Returns per recording, per decision-interval chunk: out_counts (n, 2), in_events (n,),
    hidden_counts (n, L), sops (n,).
    """
    model.eval().to(device)
    chunk = cfg.chunk
    batch = batch or cfg.eval.stream_batch
    enc_thr = model.cfg.enc_threshold
    result: dict[str, dict[str, np.ndarray]] = {}
    for b0 in range(0, len(names), batch):
        group = names[b0 : b0 + batch]
        lens = [store.meta[n]["n_samples"] for n in group]
        n_chunks = max(lens) // chunk
        x = torch.zeros(len(group), store.raw(group[0]).shape[0], n_chunks * chunk)
        for i, n in enumerate(group):
            full = store.full(n)[:, : n_chunks * chunk]
            x[i, :, : full.shape[1]] = torch.from_numpy(full)
        x = x.to(device)
        B = len(group)
        mems = model.init_state(B, device)
        ref = x[:, :, 0].clone()
        L = len(model.fcs)
        oc = torch.zeros(B, n_chunks, 2)
        ie = torch.zeros(B, n_chunks)
        hc = torch.zeros(B, n_chunks, L)
        for c in tqdm(range(n_chunks), desc=f"stream {group[0]}..+{B - 1}", leave=False):
            spikes, ref = delta_encode_stateful(x[:, :, c * chunk : (c + 1) * chunk], ref, enc_thr)
            xs = spikes.reshape(B, chunk, -1)
            ie[:, c] = xs.sum((1, 2)).cpu()
            o = torch.zeros(B, 2, device=device)
            h = [torch.zeros(B, device=device) for _ in range(L)]
            for t in range(chunk):
                out, hidden, mems = model.step(xs[:, t], mems)
                o += out
                for l, hh in enumerate(hidden):
                    h[l] += hh.sum(1)
            oc[:, c] = o.cpu()
            if L:
                hc[:, c] = torch.stack(h, 1).cpu()
        for i, n in enumerate(group):
            k = lens[i] // chunk
            sop = model.synaptic_ops(ie[i, :k], [hc[i, :k, l] for l in range(L)])
            result[n] = {
                "out_counts": oc[i, :k].numpy(),
                "in_events": ie[i, :k].numpy(),
                "hidden_counts": hc[i, :k].numpy(),
                "sops": sop.numpy(),
            }
    return result


def decisions_from_chunks(chunks: dict[str, np.ndarray], cfg: Config, logit_scale: float) -> dict[str, np.ndarray]:
    """Per-decision seizure score from a sliding sum of the last ``win_chunks`` chunk spike counts.

    Decision j covers chunks j..j+win_chunks-1 and is available at the end of that window, so the
    returned arrays align with the window table (window i <-> decision i).
    """
    k = cfg.win_chunks
    oc = chunks["out_counts"]
    csum = np.concatenate([np.zeros((1, 2)), np.cumsum(oc, axis=0)])
    win_counts = csum[k:] - csum[:-k]
    return {"score": snn_score(win_counts, cfg.win, logit_scale), "out_counts": win_counts}
