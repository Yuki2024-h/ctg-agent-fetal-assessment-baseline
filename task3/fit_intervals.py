"""Train a model with separate first-half and last-half evidence from one record."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .cadence import phase
from .evaluation import metrics, split
from .evidence import fit_evidence
from .fit_events import SEEDS, load_inputs, token_batch
from .train import load_waves


def augment(tokens, align, labels, groups, waves, indices):
    """Use one middle view per verified same-label pair, within the training split."""
    order = np.argsort(groups)
    a, b = order[:-1], order[1:]
    eligible = (groups[a] == groups[b]) & (labels[a] == labels[b]) & (align[a] * align[b] == -1)
    a, b = a[eligible], b[eligible]
    left = np.where(align[a] < 0, a, b)
    right = np.where(align[a] < 0, b, a)
    matched = np.zeros(len(left), dtype=bool)
    for start in range(0, len(left), 128):
        part = slice(start, start + 128)
        matched[part] = np.all(
            waves[indices[left[part]], 2400:] == waves[indices[right[part]], :2400], axis=1
        )
    left, right = left[matched], right[matched]
    if not len(left):
        raise ValueError("No verified training pairs for interval augmentation")
    extra = np.empty((len(left), *tokens.shape[1:]), dtype=tokens.dtype)
    for start in range(0, len(left), 128):
        part = slice(start, start + 128)
        extra[part, :, :120] = tokens[left[part], :, 60:180]
        extra[part, :, 120:] = tokens[right[part], :, 60:180]
    print("Extra training views", len(left), flush=True)
    return (
        np.concatenate([tokens, extra]),
        np.r_[align, np.zeros(len(left), np.float32)],
        np.r_[labels, labels[left]],
        np.r_[groups, groups[left]],
    )


def fit(cache, folder, full, device, middle):
    _, y, groups, _, digest, detail = load_inputs(cache, folder)
    with np.load(cache) as c:
        base = c["tokens"]
        waves = load_waves(cache, str(c["wave_sha256"]))
    tr, ca, _ = split(groups)
    if full:
        tr = np.arange(len(y))
    tokens = np.empty((len(tr), 28, 240), dtype=np.float16)
    align = np.empty(len(tr), dtype=np.float32)
    for start in range(0, len(tr), 256):
        ids = tr[start : start + 256]
        tokens[start : start + len(ids)] = token_batch(base, detail, ids)
        align[start : start + len(ids)] = phase(waves[ids])
    label = "full" if full else "dev"
    state = {"task2_sha256": digest, "nets": []}
    labels, group = y[tr], groups[tr]
    if middle:
        tokens, align, labels, group = augment(tokens, align, labels, group, waves, tr)
        label += "_aug"
    for seed in (89, 131) if middle else SEEDS:
        print("interval", label, seed, flush=True)
        net = fit_evidence(tokens, labels, group, seed, device=device, phase=align)
        state["nets"].append(net.cpu().state_dict())
        torch.save(state, folder / (label + "_intervals.pt"))
        if not full:
            with torch.inference_mode():
                scores = torch.cat(
                    [
                        net(
                            torch.from_numpy(token_batch(base, detail, ids)).float(),
                            torch.from_numpy(phase(waves[ids])),
                        )
                        for ids in np.array_split(ca, 24)
                    ]
                )
            print(metrics(y[ca], expit(scores.numpy())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/upgrade"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--middle", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.cache, args.output, args.full, args.device, args.middle)
