"""Estimate low-variability risk by marginalizing the unobserved companion regime."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from .evaluation import metrics
from .quiet_data import LEVEL, OUT, cutoff
from .research import Data
from .trajectory import trends


def micro(waves):
    """Measure small troughs and rebounds relative to each window's background."""
    raw = np.asarray(waves, dtype=np.float32).reshape(-1, 1200, 4)
    valid = np.isfinite(raw) & (raw >= 50) & (raw <= 210)
    count = valid.sum(-1)
    x = np.where(valid, raw, 0).sum(-1) / count.clip(1)
    ok = count >= 3
    out = []

    def avg(field, w):
        return uniform_filter1d(field.astype(float), w, axis=1, mode="constant")

    def filtered(w):
        support = avg(ok, w)
        return avg(x * ok, w) / support.clip(0.01), support >= 0.8

    slow, support = filtered(121)
    fast, short = filtered(5)
    residual = fast - slow
    keep = support & short & ok
    for sl in (slice(None), slice(None, 600), slice(600, None)):
        mask = keep[:, sl]
        n = mask.sum(1).clip(1)
        z = residual[:, sl]
        scale = np.sqrt(np.sum(z * z * mask, 1) / n).clip(1.5)
        norm = z / scale[:, None]
        out.append(scale)
        for sign in (-1, 1):
            excursion = norm * sign
            for depth in (0.75, 1.5, 2.25):
                burden = (excursion - depth).clip(0) * mask
                out.extend([burden.sum(1) / n, avg(burden, 15).max(1), avg(burden, 60).max(1)])
            for lag in (5, 15, 45):
                hit = (
                    (excursion[:, lag:-lag] > 1.25)
                    & mask[:, lag:-lag]
                    & mask[:, 2 * lag :]
                    & mask[:, : -2 * lag]
                )
                center = excursion[:, lag:-lag]
                pre = center - excursion[:, : -2 * lag]
                post = center - excursion[:, 2 * lag :]
                total = hit.sum(1).clip(1)
                out.extend(
                    [
                        (hit * pre).sum(1) / total,
                        (hit * post).sum(1) / total,
                        (hit * np.minimum(pre, post)).sum(1) / total,
                    ]
                )
        for lag in (1, 5, 15, 45, 120):
            adjacent = mask[:, lag:] & mask[:, :-lag]
            diff = norm[:, lag:] - norm[:, :-lag]
            denom = adjacent.sum(1).clip(1)
            out.extend(
                [
                    (adjacent * abs(diff)).sum(1) / denom,
                    (adjacent * diff**3).sum(1) / denom,
                    (adjacent * norm[:, lag:] * norm[:, :-lag]).sum(1) / denom,
                ]
            )
    return np.column_stack(out).astype(np.float32)


def features_for(waves, features, tokens):
    return np.column_stack([features, trends(tokens), micro(waves)])


def pair_regime(groups, align, low):
    """Assign each training window its own partner's variability indicator."""
    _, counts = np.unique(groups, return_counts=True)
    if np.any(counts != 2):
        raise ValueError("Need paired training groups")
    first, second = np.argsort(groups).reshape(-1, 2).T
    if not np.all(align[first] * align[second] == -1):
        raise ValueError("Expected complementary phase codes")
    sibling = np.empty_like(low)
    sibling[first] = low[second]
    sibling[second] = low[first]
    return sibling


def normalize(x, a, median, spread):
    z = np.arcsinh((x - median) / spread).clip(-3, 3)
    return np.column_stack([np.ones(len(x)) * 3, a * 1.5, z, z * a[:, None] * 0.36])


def fit_head(design, labels, dim):
    """Fit joint class logits. Separate label and regime effects share information."""
    onehot = np.eye(dim)[labels]

    def loss(w):
        beta = w.reshape(design.shape[1], dim)
        z = design @ beta
        nll = np.mean(logsumexp(z, axis=1) - (z * onehot).sum(1))
        grad = design.T @ (softmax(z, axis=1) - onehot) / len(z)
        return nll + 0.018 * w @ w, grad.ravel() + 0.036 * w

    fit = minimize(
        loss, np.zeros(design.shape[1] * dim), jac=True, method="L-BFGS-B", options={"maxiter": 220}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x.reshape(design.shape[1], dim)


def marginal(z):
    """The pair status is latent at inference. Sum the two outcomes for each label."""
    positive = np.asarray(logsumexp(z[:, 1::2], axis=1))
    negative = np.asarray(logsumexp(z[:, ::2], axis=1))
    return positive - negative


class Predictor:
    def __init__(self, state, device="cpu"):
        self.med, self.spread, self.beta = [
            state[key].numpy() for key in ("median", "spread", "beta")
        ]

    def logits(self, waves, features, tokens, alignment):
        x = features_for(waves, features, tokens)
        design = normalize(x, np.asarray(alignment), self.med, self.spread)
        return marginal(design @ self.beta)


def fit(full):
    d = Data()
    cut = cutoff(d)
    prefix = "full" if full else "dev"
    ix = np.arange(len(d.y)) if full else d.tr
    low = d.x[ix, LEVEL] <= cut
    partner = pair_regime(d.groups[ix], d.phase[ix], low)
    ix = ix[low]
    labels = d.y[ix]
    companion_high = (~partner[low]).astype(int)
    print(prefix, "specialist", len(ix), labels.sum(), flush=True)
    x = np.vstack(
        [
            features_for(d.waves[b], d.x[b], d.tokens[b])
            for b in np.array_split(ix, (len(ix) + 95) // 96)
        ]
    )
    lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0)
    spread = np.where(hi > lo, (hi - lo) / 2, 1.0)
    design = normalize(x, d.phase[ix], mid, spread)
    print("columns", design.shape, flush=True)
    rates = {}
    for phase in (-1, 1):
        for high in (0, 1):
            subset = (d.phase[ix] == phase) & (companion_high == high)
            rates[f"{phase}_{high}"] = [int(subset.sum()), float(labels[subset].mean())]
    for key, targets, dim in [
        ("specialist", labels + 2 * companion_high, 4),
        ("simple", labels, 2),
    ]:
        beta = fit_head(design, targets, dim)
        state = {
            "digest": d.digest,
            "median": torch.from_numpy(mid),
            "spread": torch.from_numpy(spread),
            "beta": torch.from_numpy(beta),
            "rates": rates,
            "cutoff": cut,
        }
        torch.save(state, OUT / f"{prefix}_{key}.pt")
        if not full:
            model = Predictor(state)
            ids = d.ca[d.x[d.ca, LEVEL] <= cut]
            margin = np.concatenate(
                [
                    model.logits(d.waves[b], d.x[b], d.tokens[b], d.phase[b])
                    for b in np.array_split(ids, 16)
                ]
            )
            print(key, metrics(d.y[ids], expit(margin)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fit(args.full)
