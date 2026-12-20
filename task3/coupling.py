"""Calibration screen for synchronous and lagged interactions between pretrained feature maps."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .cross_rank import prepare, signatures
from .evaluation import metrics
from .hard import OUT, global_design
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .rank_policy import columns, ordering, pairwise, predict
from .refine import read, write
from .research import Data


def basis(x):
    """Find high-variance directions for each stream using fit records only."""
    values = x.transpose(0, 2, 1).reshape(-1, x.shape[1]).astype(np.float32)
    mean = values.mean(0)
    centered = values - mean
    scale = centered.std(0).clip(0.02)
    z = centered / scale
    ev, vec = np.linalg.eigh(z.T @ z / len(z))
    proj = (vec[:, -16:] / np.sqrt(ev[-16:].clip(0.01))) / scale[:, None]
    return mean, proj


def summary(view):
    summaries = []
    for stream in np.split(view[:, 28:].astype(np.float32), 2, axis=1):
        for half in np.split(stream, 2, axis=2):
            summaries.extend([half.mean(-1), half.std(-1)])
    return np.column_stack(summaries)


def pooled_score(views, features, a, state):
    x = np.column_stack([features, summary(views)])
    h = transform(x, state["center"].numpy(), state["scale"].numpy())
    return global_design(h, np.asarray(a)) @ state["beta"].numpy()


def train(raw, y, phase):
    lo, mid, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, 0.5 * (hi - lo), 1.0)
    h = global_design(transform(raw, mid, scale), phase)

    def loss(b):
        z = (h @ b.astype(np.float32)).astype(float)
        grad = (expit(z) - y) / len(y)
        return np.mean(np.logaddexp(0, z) - y * z) + 0.025 * b @ b, h.T @ grad.astype(
            np.float32
        ) + 0.05 * b

    res = minimize(
        loss,
        np.zeros(h.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 180, "ftol": 1e-8},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return {
        "center": torch.from_numpy(mid),
        "scale": torch.from_numpy(scale),
        "beta": torch.from_numpy(res.x),
        "encoders": signatures(),
    }


def coupling(view, axes):
    projected = []
    summaries = [summary(view)]
    for x, (mu, p) in zip(
        np.split(view[:, 28:].astype(np.float32), 2, axis=1), axes, strict=True
    ):
        centered = x.transpose(0, 2, 1) - mu
        local = centered @ p
        projected.append(local)
    a, b = projected
    for u, v in zip(np.split(a, 2, axis=1), np.split(b, 2, axis=1), strict=True):
        x = u - u.mean(1, keepdims=True)
        y = v - v.mean(1, keepdims=True)
        cov = x.transpose(0, 2, 1) @ y / 30
        shifted = (
            x[:, 1:].transpose(0, 2, 1) @ y[:, :-1]
            - x[:, :-1].transpose(0, 2, 1) @ y[:, 1:]
        )
        summaries.extend([cov.reshape(len(a), -1), shifted.reshape(len(a), -1) / 29])
    return np.column_stack(summaries)


def screen(d):
    data = prepare(d)
    chosen = np.random.default_rng(374).choice(d.tr, 600, replace=False)
    axes = [basis(s) for s in np.split(data[chosen, 28:], 2, axis=1)]

    def build(j):
        return np.column_stack([d.x[j], coupling(data[j], axes)])

    x = np.vstack([build(j) for j in np.array_split(d.tr, 150)])
    v = np.vstack([build(j) for j in np.array_split(d.ca, 25)])
    low = d.x[d.ca, LEVEL] <= cutoff(d)
    del d.waves, d.tokens
    y = d.y[d.tr]
    ca, a, g = d.y[d.ca], d.phase[d.ca], d.groups[d.ca]
    report: dict[str, object] = {
        "scope": "Calibration only, relative to the frozen V6 recipe. No holdout selection."
    }
    for name, width in (
        ("means_and_scales", d.x.shape[1] + 1024),
        ("with_coupling", x.shape[1]),
    ):
        raw = x[:, :width]
        state = train(raw, y, d.phase[d.tr])
        if name == "means_and_scales":
            torch.save(state, OUT / "dev_pool.pt")
        pred = (
            global_design(
                transform(
                    v[:, :width], state["center"].numpy(), state["scale"].numpy()
                ),
                a,
            )
            @ state["beta"].numpy()
        )
        recipe = read(OUT / "frozen.json")["recipe"]
        with np.load(OUT / "cal.npz") as s:
            base = columns(s, recipe)
        values = np.column_stack([base, pred])
        oof = np.zeros(len(ca))
        for fold in np.array_split(
            np.random.default_rng(5).permutation(np.unique(g)), 5
        ):
            valid = np.isin(g, fold)
            beta, dev = pairwise(values[~valid], ca[~valid], a[~valid], True)
            oof[valid] = predict(
                values[valid],
                a[valid],
                {"blend": beta, "phase_blend": dev, "correction": [0.0, 0.0]},
            )
        report[name] = {
            "single": metrics(ca, expit(pred))["auroc"],
            "stacked": ordering(ca, oof, low),
        }
        print(name, report[name], flush=True)
    write(OUT / "coupling.json", report)


if __name__ == "__main__":
    torch.set_num_threads(2)
    screen(Data())
