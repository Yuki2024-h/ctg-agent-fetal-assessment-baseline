"""Local development protocol. No competition scoring code or hidden labels."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def split(groups, seed=18457):
    """Freeze 70/10/20 partitions before looking at the outcomes."""
    unique = np.random.default_rng(seed).permutation(np.unique(groups))
    boundaries = [int(len(unique) * p) for p in (0.7, 0.8)]
    return tuple(np.flatnonzero(np.isin(groups, s)) for s in np.split(unique, boundaries))


def metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    if (
        y.shape != p.shape
        or y.ndim != 1
        or set(np.unique(y)) != {0, 1}
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Need both binary classes and aligned finite probabilities in [0,1]")
    actual, pred = y == 1, p >= 0.5
    tp, tn = int((actual & pred).sum()), int((~actual & ~pred).sum())
    fp, fn = int((~actual & pred).sum()), int((actual & ~pred).sum())
    npos, nneg = tp + fn, tn + fp
    auc = (rankdata(p)[actual].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    denominator = np.sqrt(float(npos * nneg * (tp + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    return {
        "auroc": float(auc),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "normalized_mcc": float((mcc + 1) / 2),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def fit_blend(logits, y):
    """Regularized nonnegative logistic stacking, fitted on calibration groups."""

    def objective(params):
        z = logits @ params[:-1] + params[-1]
        nll = np.logaddexp(0.0, z) - y * z
        return nll.mean() + 0.001 * np.square(params[:-1]).sum()

    d = logits.shape[1]
    fit = minimize(
        objective, np.r_[np.ones(d) / d, 0.0], method="L-BFGS-B", bounds=[(0, 4)] * d + [(-4, 4)]
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def decision_shift(logits, y):
    """Tune a modest log-odds offset for F1 and normalized MCC on calibration only."""
    grid = np.arange(-10, 21) / 20
    scores = [metrics(y, expit(logits + v)) for v in grid]
    # Local preference only. The organizers have not specified aggregate weights.
    utility = [s["f1"] + s["normalized_mcc"] - 0.025 * v**2 for s, v in zip(scores, grid)]
    return float(grid[np.argmax(utility)])


def intervals(y, p, groups, repeats=500):
    """Percentile intervals. Resample whole overlap components, never isolated rows."""
    rng = np.random.default_rng(2027)
    _, indices, counts = np.unique(groups, return_inverse=True, return_counts=True)
    parts = np.split(np.argsort(indices), counts.cumsum()[:-1])
    samples = []
    for _ in range(repeats):
        idx = np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))])
        if len(np.unique(y[idx])) == 2:
            samples.append(metrics(y[idx], p[idx]))
    return {
        k: np.percentile([s[k] for s in samples], [2.5, 97.5]).tolist()
        for k in ("auroc", "f1", "normalized_mcc", "brier")
    }
