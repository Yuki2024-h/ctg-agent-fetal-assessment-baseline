"""Summarize dynamics separately over ten- and twenty-minute horizons."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.special import expit

from .evaluation import metrics


def trends(tokens):
    t = np.asarray(tokens, dtype=np.float16).astype(np.float32)
    features = []
    for size in (240, 120):
        z = t.reshape(len(t), -1, size)
        features.extend([z.mean(-1), z.std(-1)])
        for span in (4, 12):
            smooth = uniform_filter1d(z, span, axis=-1, mode="nearest")
            features.extend([smooth.max(-1), smooth.min(-1)])
        for lag in (1, 12):
            features.append(np.mean(np.abs(z[:, :, lag:] - z[:, :, :-lag]), -1))
    return np.column_stack(features)


def design(x, alignment, center, scale):
    v = np.arcsinh((x - center) / scale).clip(-3, 3)
    a = alignment[:, None]
    # Shrink interactions more strongly than the same feature's common coefficient.
    return np.column_stack([v, np.ones(len(v)), a * 0.8, v * a * 0.36])


def coefficients(x, y):
    def loss(b):
        m = x @ b
        return (
            np.mean(np.logaddexp(0, m) - y * m) + 0.012 * (b @ b),
            ((expit(m) - y) @ x) / len(m) + 0.024 * b,
        )

    fit = minimize(
        loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


class Predictor:
    def __init__(self, state):
        self.center, self.scale, self.beta = [state[k].numpy() for k in ("center", "scale", "beta")]

    def logits(self, x, tokens, alignment):
        features = np.column_stack([trends(tokens), x])
        return design(features, alignment, self.center, self.scale) @ self.beta


def fit(full):
    from .research import ROOT, Data

    d = Data()
    ids = np.arange(len(d.y)) if full else d.tr
    label = "full" if full else "dev"
    extra = np.vstack([trends(d.tokens[part]) for part in np.array_split(ids, 220)])
    x = np.column_stack([extra, d.x[ids]])
    lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0)
    scale = np.where(hi > lo, (hi - lo) / 2, 1.0)
    beta = coefficients(design(x, d.phase[ids], mid, scale), d.y[ids])
    state = {
        "digest": d.digest,
        "center": torch.from_numpy(mid),
        "scale": torch.from_numpy(scale),
        "beta": torch.from_numpy(beta),
    }
    torch.save(state, ROOT / f"{label}_trajectory.pt")
    if not full:
        model = Predictor(state)
        z = np.concatenate(
            [model.logits(d.x[i], d.tokens[i], d.phase[i]) for i in np.array_split(d.ca, 24)]
        )
        print("Trajectory", metrics(d.y[d.ca], expit(z)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    fit(args.full)
