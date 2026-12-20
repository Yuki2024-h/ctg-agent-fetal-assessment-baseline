"""Optimize smooth concordance on the entire fit set without storing pair matrices."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .activation_rank import fingerprint
from .chase_policy import smooth_auc
from .evaluation import metrics
from .hard import OUT, global_design
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import Data
from .trajectory import trends


def solve(design, y, a, low):
    """Follow a pointwise warm start with two successively narrower ranking bands."""
    beta = np.zeros(design.shape[1])
    result = {}
    blocks = [(np.ones(len(y), bool), 0.6), (low, 0.25), (a < 0, 0.15)]
    for width in (0.0, 1.25, 0.55):
        prior = beta.copy()

        def objective(b, tau=width, reference=prior, matrix: np.ndarray = design):
            z = (matrix @ b.astype(matrix.dtype)).astype(float)
            fraction = 0.35 if tau else 1.0
            value = fraction * np.mean(np.logaddexp(0, z) - y * z)
            grad = fraction * (expit(z) - y) / len(y)
            if tau:
                for mask, weight in blocks:
                    risk, g = smooth_auc(z[mask], y[mask], tau)
                    value += (1 - fraction) * weight * risk
                    grad[mask] += (1 - fraction) * weight * g
            penalty = 0.012 * fraction
            drift = 0.045 if tau else 0.0
            delta = b - reference
            value += penalty * (b @ b) + drift * (delta @ delta)
            derivative = (matrix.T @ grad.astype(matrix.dtype)).astype(float)
            return value, derivative + 2 * penalty * b + 2 * drift * delta

        fit = minimize(
            objective,
            beta,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 180, "ftol": 1e-8, "maxls": 40},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        beta = fit.x
        print("Band", width, "iterations", fit.nit, flush=True)
        result["activation_all" if width else "activation_rank_control"] = beta.astype(
            np.float32
        )
    return result


def fit(full):
    d = Data()
    del d.waves
    with np.load(OUT / "activation.npz") as src:
        if str(src["digest"]) != d.digest or str(src["native"]) != fingerprint():
            raise ValueError("Regenerate waveform maps using task3.activation_rank")
        views = src["data"]
    ix = np.arange(len(d.y)) if full else d.tr

    def build(j):
        return np.column_stack([d.x[j], trends(d.tokens[j]), views[j]])

    raw = np.vstack([build(i) for i in np.array_split(ix, 1 + len(ix) // 96)])
    lo, mid, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, (hi - lo) * 0.5, 1.0)
    x = transform(raw, mid, scale)
    low = d.x[:, LEVEL] <= cutoff(d)
    del raw
    cal = None
    if not full:
        cal = global_design(
            transform(
                np.vstack([build(i) for i in np.array_split(d.ca, 36)]), mid, scale
            ),
            d.phase[d.ca],
        )
    del d.tokens
    design = global_design(x, d.phase[ix])
    del x
    betas = solve(design, d.y[ix], d.phase[ix], low[ix])
    prefix = "full" if full else "dev"
    for name, beta in betas.items():
        state = {
            "digest": d.digest,
            "center": torch.from_numpy(mid),
            "native": fingerprint(),
            "scale": torch.from_numpy(scale),
            "beta": torch.from_numpy(beta),
        }
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if cal is not None:
            p = expit(cal @ beta)
            truth = d.y[d.ca]
            mask = low[d.ca]
            print(name, metrics(truth, p), metrics(truth[mask], p[mask]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
