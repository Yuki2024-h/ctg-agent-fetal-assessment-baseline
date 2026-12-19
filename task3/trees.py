"""Small symmetric gradient-boosted trees. Training and inference use NumPy."""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def _best_split(x, leaves, n_leaves, g, h, n_bins, penalty):
    # One feature and threshold per level. Histograms cover all parent leaves.
    feature_offset = np.arange(len(x))[:, None] * n_leaves * n_bins
    bins = (x + leaves * n_bins + feature_offset).ravel()
    shape = (len(x), n_leaves, n_bins)

    def histogram(v):
        totals = np.bincount(bins, np.tile(v, len(x)), minlength=np.prod(shape))
        c = totals.reshape(shape).cumsum(axis=2)
        return c[:, :, :-1], c[:, :, -1:] - c[:, :, :-1]

    gl, gr = histogram(g)
    hl, hr = histogram(h)
    score = (gl**2 / (hl + penalty) + gr**2 / (hr + penalty)).sum(axis=1)
    return np.unravel_index(score.argmax(), score.shape)


def fit_trees(features, labels, *, seed, rounds=300, depth=5, n_bins=48):
    """Stochastic logistic boosting with training-only quantile cuts."""
    rng = np.random.default_rng(seed)
    n, d = features.shape
    cuts = np.quantile(features, np.arange(1, n_bins) / n_bins, axis=0).T
    x = np.stack(
        [np.searchsorted(c, col, side="right") for c, col in zip(cuts, features.T)]
    ).astype(np.int32)
    splits = np.empty((rounds, depth), dtype=np.int32)
    thresholds = np.empty((rounds, depth), dtype=np.float64)
    values = np.empty((rounds, 2**depth))
    margin = np.zeros(n)
    penalty = 3.0
    for r in range(rounds):
        p = expit(margin)
        g, h = labels - p, p * (1 - p)
        sample = rng.choice(n, max(1, int(0.72 * n)), replace=False)
        leaves = np.zeros(n, dtype=np.int32)
        for level in range(depth):
            cols = rng.choice(d, min(28, d), replace=False)
            j, cut = _best_split(
                x[np.ix_(cols, sample)],
                leaves[sample],
                2**level,
                g[sample],
                h[sample],
                n_bins,
                penalty,
            )
            col = cols[j]
            splits[r, level] = col
            thresholds[r, level] = cuts[col, cut]
            leaves = 2 * leaves + (x[col] > cut)
        numerator = np.bincount(leaves[sample], g[sample], minlength=2**depth)
        weight = np.bincount(leaves[sample], h[sample], minlength=2**depth)
        values[r] = 0.065 * numerator / (weight + penalty)
        margin += values[r, leaves]
    return {"splits": splits, "thresholds": thresholds, "values": values}


def predict_trees(model, x):
    """Use the original input scale for threshold comparisons."""
    splits, thresholds = model["splits"], model["thresholds"]
    leaves = np.zeros((len(x), len(splits)), dtype=np.int32)
    for col, cut in zip(splits.T, thresholds.T):
        leaves = 2 * leaves + (x[:, col] >= cut)
    return model["values"][np.arange(len(splits)), leaves].sum(axis=1)
