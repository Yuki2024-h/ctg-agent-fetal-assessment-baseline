"""Calibration-only test of partial pooling for low-variability windows."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .evaluation import metrics
from .refine import forward, load_states, margin, matrix, write
from .research import CACHE, ROOT, Data
from .upgrade import candidate


def fit_local(z, y, quiet, alignment):
    """Shrink intercept and slope corrections toward the shared classifier."""

    def loss(params):
        h = correct(z, quiet, alignment, params)
        return np.mean(np.logaddexp(h, 0) - y * h) + 0.01 * (params @ params)

    fit = minimize(loss, np.zeros(3), method="L-BFGS-B", bounds=[(-0.5, 0.5)] * 3)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def correct(z, quiet, alignment, params):
    bias, slope, phase = params
    return z + quiet * (bias + slope * z + phase * alignment)


def run(d):
    base, states = load_states(d)
    idx = d.ca
    scores = forward(d, idx, base, states)
    x = matrix(scores, (*base["branches"], *states))
    y, g, a = d.y[idx], d.groups[idx], d.phase[idx]
    with np.load(CACHE) as c:
        sd = c["X"][:, c["names"].tolist().index("level_std")]
    cutoff = float(np.median(sd[d.tr]))
    quiet = sd[idx] <= cutoff
    base_z = np.empty(len(y))
    local_z = np.empty(len(y))
    for fold in np.array_split(np.random.default_rng(5).permutation(np.unique(g)), 5):
        valid = np.isin(g, fold)
        shared = candidate(x[~valid], y[~valid], a[~valid])
        z = margin(x, a, *shared)
        params = fit_local(z[~valid], y[~valid], quiet[~valid], a[~valid])
        base_z[valid] = z[valid]
        local_z[valid] = correct(z[valid], quiet[valid], a[valid], params)
    report = {
        "split": "calibration only, group-disjoint five-fold",
        "fit_median": cutoff,
        "n": len(y),
        "quiet_n": int(quiet.sum()),
    }
    for name, z in (("combined", base_z), ("quiet_recalibration", local_z)):
        report[name] = {"all": metrics(y, expit(z)), "quiet": metrics(y[quiet], expit(z[quiet]))}
    write(ROOT / "variability.json", report)
    print(report)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Data())
