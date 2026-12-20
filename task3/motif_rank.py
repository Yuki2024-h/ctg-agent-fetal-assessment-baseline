"""Zero-sum temporal motif counts with adaptive global comparison mining."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .evaluation import metrics
from .hard import global_design, global_fit
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import ROOT, Data

OUT = Path("runs/task3/chase")
DILATIONS = (1, 2, 4, 8, 14)
N_FILTERS = 20


def bank(seed=740):
    """Choose three positive taps per nine-tap zero-sum filter and a sparse channel mix."""
    rng = np.random.default_rng(seed)
    choices = np.array(list(combinations(range(9), 3)))
    filters = []
    for _ in DILATIONS:
        taps = choices[rng.choice(len(choices), N_FILTERS, replace=False)]
        first = np.array(
            [0, 1, 2, 3, 4, 6, 7, 9, 11, 12, 13, 14, 16, 18, 20, 21, 23, 28, 29, 30]
        )
        second = rng.integers(0, 31, N_FILTERS)
        sign = rng.choice([-1.0, 0.0, 1.0], N_FILTERS, p=[0.30, 0.35, 0.35])
        sign[first == second] = 0.0
        filters.append(
            {
                "taps": torch.from_numpy(taps),
                "first": torch.from_numpy(first),
                "second": torch.from_numpy(second),
                "sign": torch.tensor(sign, dtype=torch.float32),
            }
        )
    return filters


def channels(tokens):
    x = torch.as_tensor(np.asarray(tokens, dtype=np.float16), dtype=torch.float32)
    support = x[:, 27:28]
    level = x[:, [0, 3, 14]]
    size = support.sum(-1, keepdim=True).clamp_min(1)
    mean = (level * support).sum(-1, keepdim=True) / size
    spread = (
        ((level - mean).square() * support).sum(-1, keepdim=True) / size + 0.015
    ).sqrt()
    shape = ((level - mean) / spread).clamp(-5, 5)
    return torch.cat([x, shape], 1) * support, support


def response(x, support, kernel, dilation):
    """No padding or wraparound. Suppress taps on poorly supported spans."""
    view = x.index_select(1, kernel["first"]) + kernel["sign"][
        None, :, None
    ] * x.index_select(1, kernel["second"])
    width = 240 - 8 * dilation
    z = torch.zeros(len(x), N_FILTERS, width)
    count = torch.zeros(len(x), 1, width)
    for j in range(9):
        offset = slice(j * dilation, j * dilation + width)
        weights = 3 * (kernel["taps"] == j).any(1).float() - 1
        z += weights[None, :, None] * view[:, :, offset]
        count += support[:, :, offset]
    return z, count >= 7.2


def train_bias(tokens, filters):
    x, s = channels(tokens)
    for dilation, kernel in zip(DILATIONS, filters, strict=True):
        z, valid = response(x, s, kernel, dilation)
        arr = z.transpose(1, 2)[valid[:, 0]].numpy()
        if not len(arr):
            raise ValueError("No supported training responses")
        kernel["bias"] = torch.tensor(
            np.quantile(arr, [0.08, 0.5, 0.92], axis=0), dtype=torch.float32
        )


def motifs(tokens, filters):
    x, s = channels(tokens)
    parts = []
    for dilation, kernel in zip(DILATIONS, filters, strict=True):
        z, valid = response(x, s, kernel, dilation)
        for half, mask in zip(z.chunk(2, -1), valid.chunk(2, -1), strict=True):
            den = mask.sum(-1).clamp_min(1)
            parts.extend(
                [
                    ((half > b[None, :, None]) & mask).sum(-1) / den
                    for b in kernel["bias"]
                ]
            )
            parts.append((half.abs() * mask).sum(-1) / den)
    return torch.cat(parts, 1).numpy()


class Predictor:
    def __init__(self, state, device="cpu"):
        self.filters = state["filters"]
        self.center, self.scale, self.beta = (
            state[key].numpy() for key in ("center", "scale", "beta")
        )

    def logits(self, waves, features, tokens, alignment):
        x = np.column_stack([features, motifs(tokens, self.filters)])
        x = transform(x, self.center, self.scale)
        return global_design(x, np.asarray(alignment)) @ self.beta


def fit(full):
    d = Data()
    del d.waves
    ix = np.arange(len(d.y)) if full else d.tr
    filters = bank()
    sample = np.random.default_rng(379).choice(ix, 256, replace=False)
    train_bias(d.tokens[sample], filters)
    print("Fit thresholds", flush=True)
    x = np.empty((len(ix), d.x.shape[1] + 8 * N_FILTERS * len(filters)), np.float32)
    for start in range(0, len(ix), 96):
        i = ix[start : start + 96]
        x[start : start + len(i)] = np.column_stack(
            [d.x[i], motifs(d.tokens[i], filters)]
        )
        if start % 3840 == 0:
            print(start, len(ix), flush=True)
    del d.tokens
    lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, 0.5 * (hi - lo), 1.0).astype(np.float32)
    x = transform(x, mid, scale)
    cut = cutoff(d)
    beta = global_fit(x, d.y[ix], d.phase[ix], d.x[ix, LEVEL] <= cut)
    del x
    state = {
        "digest": d.digest,
        "filters": filters,
        "center": torch.from_numpy(mid),
        "scale": torch.from_numpy(scale),
        "beta": torch.from_numpy(beta),
    }
    prefix = "full" if full else "dev"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / f"{prefix}_motif_rank.pt")
    if not full:
        model = Predictor(state)
        t = np.load(ROOT / "tokens.npy", mmap_mode="r")
        p = expit(
            np.concatenate(
                [
                    model.logits(None, d.x[i], t[i], d.phase[i])
                    for i in np.array_split(d.ca, 32)
                ]
            )
        )
        y = d.y[d.ca]
        q = d.x[d.ca, LEVEL] <= cut
        print("Motif", metrics(y, p), metrics(y[q], p[q]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.full)
