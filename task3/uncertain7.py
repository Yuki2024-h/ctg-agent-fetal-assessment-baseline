"""Estimate view disagreement from grouped out-of-fold predictions and marginalize it."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit

from .coupling import summary
from .cross_rank import prepare, signatures
from .evaluation import metrics
from .hard import global_design
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import Data
from .residual_rank import basis, ridge, scaling

OUT = Path("runs/task3/deep")


def descriptors(maps, features):
    """Summarize persistent and transient activity in each frozen feature stream."""
    z = np.asarray(maps, dtype=np.float32)[:, 28:]
    sustained = z.reshape(len(z), 256, 10, 6).mean(-1)
    movement = np.abs(np.diff(sustained, axis=2)).mean(-1)
    burst = np.partition(z, -3, axis=2)[:, :, -3:].mean(-1) - sustained.max(-1)
    return np.column_stack([features, summary(maps), movement, burst]).astype(
        np.float32
    )


def disagreement(raw, y, folds=5):
    """Each consecutive early/late pair stays together through cross-fitting.

    Use only fit-fold labels in the two directional ridge regressions. The gap
    approximates contextual ambiguity, not a known probability of mislabeling.
    """
    if len(raw) != 2 * len(y) or not 2 <= folds <= len(y):
        raise ValueError("Need one target per complete pair and at least two folds")
    scores = np.empty((len(y), 2), np.float32)
    # Fixed subsampling bounds the cost of separate fold and phase fits.
    cols = np.random.default_rng(192).choice(
        raw.shape[1], min(672, raw.shape[1]), replace=False
    )
    pair = raw[:, cols].reshape(len(y), 2, -1)
    for val in np.array_split(np.random.default_rng(417).permutation(len(y)), folds):
        keep = np.ones(len(y), bool)
        keep[val] = False
        for phase in (0, 1):
            fit = pair[keep, phase]
            center, scale = scaling(fit)
            beta = ridge(basis(fit, center, scale), 2 * y[keep] - 1)
            scores[val, phase] = basis(pair[val, phase], center, scale) @ beta
    p = expit(3 * scores)
    gap = np.abs(p[:, 0] - p[:, 1])
    # Soft membership in two regimes. The bandwidth is fixed for all folds.
    return np.repeat(expit((gap - 0.22) / 0.055), 2)


def optimize(h, y, penalty, gate=None):
    """A shared score plus a shrunken deviation for uncertain views."""
    n, d = h.shape
    split = gate is not None

    def objective(b):
        z = (h @ b[:d].astype(np.float32)).astype(float)

        def loss(value):
            return np.logaddexp(0, value) - y * value

        if gate is None:
            v = loss(z).mean()
            grad = (h.T @ ((expit(z) - y) / n).astype(np.float32)).astype(float)
        else:
            r = (h @ b[d:].astype(np.float32)).astype(float)
            left, right = z - r, z + r
            v = ((1 - gate) * loss(left) + gate * loss(right)).mean()
            g1 = (1 - gate) * (expit(left) - y) / n
            g2 = gate * (expit(right) - y) / n
            grad = np.r_[
                h.T @ (g1 + g2).astype(np.float32), h.T @ (g2 - g1).astype(np.float32)
            ].astype(float)
        prior = (
            np.r_[np.full(d, penalty), np.full(d, 0.055)]
            if split
            else np.full(d, penalty)
        )
        return v + prior @ (b * b), grad + 2 * prior * b

    res = minimize(
        objective,
        np.zeros(d * (1 + int(split))),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-8, "maxls": 40},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.astype(np.float32)


def marginal(h, beta, gate):
    if gate is None:
        return h @ beta
    common, delta = np.split(beta, 2)
    base = h @ common
    change = h @ delta
    weight = expit(h @ gate)
    p = (1 - weight) * expit(base - change) + weight * expit(base + change)
    return logit(p.clip(1e-7, 1 - 1e-7))


class Predictor:
    def __init__(self, state, device="cpu"):
        self.mid, self.scale, self.beta = [
            state[k].numpy() for k in ("mid", "scale", "beta")
        ]
        self.gate = None if state["gate"] is None else state["gate"].numpy()

    def logits(self, maps, features, alignment):
        x = transform(descriptors(maps, features), self.mid, self.scale)
        return marginal(global_design(x, np.asarray(alignment)), self.beta, self.gate)


def train(full):
    d = Data()
    ix = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr).ravel()
    data = prepare(d)
    del d.waves, d.tokens
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.empty((len(ix), d.x.shape[1] + 1536), np.float32)
    for start in range(0, len(ix), 96):
        j = ix[start : start + 96]
        raw[start : start + len(j)] = descriptors(data[j], d.x[j])
    if full:
        data = None
    print("Views", raw.shape, flush=True)
    y = d.y[ix].astype(np.float32)
    gate = disagreement(raw, y[::2])
    print("Mean soft disagreement", float(gate.mean()), flush=True)
    mid, scale = scaling(raw)
    scaled = transform(raw, mid, scale)
    del raw
    h = global_design(scaled, d.phase[ix])
    del scaled
    prefix = "full" if full else "dev"
    for control in (True, False):
        gate_beta = None if control else torch.from_numpy(optimize(h, gate, 0.05))
        print("Gate fit", control, flush=True)
        beta = optimize(h, y, 0.025, None if control else gate)
        state = {
            "digest": d.digest,
            "encoders": signatures(),
            "mid": torch.from_numpy(mid),
            "scale": torch.from_numpy(scale),
            "beta": torch.from_numpy(beta),
            "gate": gate_beta,
        }
        name = "uncertain7_control" if control else "uncertain7"
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if data is not None:
            model = Predictor(state)
            p = expit(
                np.concatenate(
                    [
                        model.logits(data[j], d.x[j], d.phase[j])
                        for j in np.array_split(d.ca, 40)
                    ]
                )
            )
            q = d.x[d.ca, LEVEL] <= cutoff(d)
            labels = d.y[d.ca]
            print(name, metrics(labels, p), metrics(labels[q], p[q]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    train(parser.parse_args().full)
