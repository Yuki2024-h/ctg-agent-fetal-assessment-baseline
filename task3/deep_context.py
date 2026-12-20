"""Compare single-view logits and an auxiliary two-view loss on the fit groups."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .deep_maps import OUT, cache
from .deep_readout import describe
from .domain7 import center
from .evaluation import metrics
from .hard import global_design
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data


def objective(b, h, y, strength):
    # Train jointly on the two per-view scores and their weighted average.
    n = len(y)
    z = (h @ b.astype(np.float32)).astype(float).reshape(-1, 2)
    yz = y[:, None]
    v = (np.logaddexp(0, z) - yz * z).mean()
    grad = (expit(z) - yz) / (2 * n)
    # A fixed weighted combination keeps the joint term on the logit scale.
    weights = np.asarray([0.3, 0.7])
    u = z @ weights
    v += strength * (np.logaddexp(0, u) - y * u).mean()
    grad += strength * (expit(u) - y)[:, None] * weights / n
    return v + 0.025 * b @ b, h.T @ grad.ravel().astype(np.float32) + 0.05 * b


def fit(h, y, strength):
    solution = minimize(
        objective,
        np.zeros(h.shape[1]),
        args=(h, y, strength),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 240, "ftol": 1e-8, "maxls": 40},
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def build(d, maps, ix):
    return np.vstack(
        [
            describe(maps[i], d.x[i], "joint")
            for i in np.array_split(ix, 1 + len(ix) // 128)
        ]
    )


def run(d):
    maps = cache(d)
    tr = ordered_pairs(d, d.tr)
    ca = d.ca
    raw = build(d, maps, tr.ravel())
    norms = center(raw)
    h = global_design(transform(raw, *norms), d.phase[tr.ravel()])
    del raw
    v = global_design(transform(build(d, maps, ca), *norms), d.phase[ca])
    low = d.x[ca, LEVEL] <= cutoff(d)
    report = {}
    for strength in (0.0, 0.4, 1.5, 4.0):
        beta = fit(h, d.y[tr[:, 0]].astype(float), strength)
        z = v @ beta
        result = {
            part: metrics(d.y[ca][m], expit(z[m]))["auroc"]
            for part, m in (
                ("all", np.ones(len(ca), bool)),
                ("quiet", low),
                ("early", d.phase[ca] < 0),
                ("late", d.phase[ca] > 0),
            )
        }
        report[str(strength)] = result
        np.save(OUT / f"context_{strength}_cal.npy", z)
        print(strength, result, flush=True)
    write(OUT / "context.json", report)


if __name__ == "__main__":
    run(Data())
