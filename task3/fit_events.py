"""Fit the event-aware branches. Keep tuning and final holdout evaluation separate."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .evaluation import split
from .evidence import fit_evidence
from .trees import fit_trees

SEEDS = (41, 73)


def load_inputs(cache, folder):
    with np.load(folder / "events.npz") as event, np.load(cache) as raw:
        if raw["wave_sha256"] != event["wave_sha256"] or raw["segmented"]:
            raise ValueError("Event and native caches must match")
        detail = np.load(folder / "signal.npy", mmap_mode="r")
        if hashlib.sha256(detail.data).hexdigest() != str(event["signal_sha256"]):
            raise ValueError("Signal cache integrity check failed")
        x = np.column_stack([raw["X"], event["X"]])
        names = raw["names"].tolist() + event["names"].tolist()
        return x, raw["y"], raw["groups"], names, str(event["task2_sha256"]), detail


def token_batch(base, detail, idx):
    return np.concatenate([base[idx], detail[idx]], axis=1)


def fit(cache, folder, full, device):
    x, y, g, names, digest, detail = load_inputs(cache, folder)
    idx = np.arange(len(y)) if full else split(g)[0]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    label = "full" if full else "dev"
    state = {"names": names, "task2_sha256": digest, "trees": [], "nets": []}
    for seed in SEEDS:
        print("Trees", label, seed, flush=True)
        m = fit_trees(x[idx], y[idx], seed=seed, rounds=350)
        state["trees"].append({k: torch.from_numpy(v) for k, v in m.items()})
    # Fill one compact training buffer, avoiding a second full-sized copy.
    with np.load(cache) as c:
        base = c["tokens"]
    tokens = np.empty((len(idx), 28, 240), dtype=np.float16)
    for start in range(0, len(idx), 256):
        batch = idx[start : start + 256]
        tokens[start : start + len(batch)] = token_batch(base, detail, batch)
    del base, detail
    for seed in SEEDS:
        print("Evidence", label, seed, flush=True)
        net = fit_evidence(tokens, y[idx], g[idx], seed=seed, device=device)
        state["nets"].append(net.cpu().state_dict())
    torch.save(state, folder / (label + "_events.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/upgrade"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.cache, args.output, args.full, args.device)
