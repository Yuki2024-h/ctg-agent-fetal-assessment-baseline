"""Nonlinear interactions of the frozen feature summaries via random Fourier features."""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from scipy.special import expit

from .coupling import train
from .cross_rank import prepare
from .deep_maps import OUT
from .evaluation import metrics
from .hard import global_design
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import Data
from .uncertain7 import descriptors


def basis(width):
    rng = np.random.default_rng(1945)
    freq = np.repeat(np.asarray([0.4, 0.9, 1.8], np.float32), 256)
    return (
        rng.standard_normal((width, len(freq)), dtype=np.float32)
        * freq
        / math.sqrt(width)
    )


def expand(x, center, scale):
    h = transform(x, center, scale)
    q = h @ basis(h.shape[1])
    return np.column_stack([h, np.sin(q), np.cos(q)]).astype(np.float32)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.params = [
            state[k].numpy() for k in ("mu", "sd", "center", "scale", "beta")
        ]

    def logits(self, maps, features, alignment):
        mu, sd, c, s, b = self.params
        x = expand(descriptors(maps, features), mu, sd)
        return global_design(transform(x, c, s), alignment) @ b


def fit(full):
    d = Data()
    del d.tokens, d.waves
    x = prepare(d)
    ix = np.arange(len(d.y)) if full else d.tr
    raw = np.vstack(
        [descriptors(x[j], d.x[j]) for j in np.array_split(ix, 1 + len(ix) // 128)]
    )
    lo, mu, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    sd = np.where(hi > lo, 0.5 * (hi - lo), 1.0)
    data = expand(raw, mu, sd)
    del raw
    state = train(data, d.y[ix], d.phase[ix])
    state.update(mu=torch.from_numpy(mu), sd=torch.from_numpy(sd), digest=d.digest)
    prefix = "full" if full else "dev"
    torch.save(state, OUT / f"{prefix}_kernel7.pt")
    if not full:
        m = Predictor(state)
        p = expit(
            np.concatenate(
                [m.logits(x[i], d.x[i], d.phase[i]) for i in np.array_split(d.ca, 25)]
            )
        )
        q = d.x[d.ca, LEVEL] <= cutoff(d)
        print(metrics(d.y[d.ca], p), metrics(d.y[d.ca][q], p[q]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    fit(parser.parse_args().full)
