"""Honest group-sampled boosting on frozen maps, local responses and their gradients."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .fusion import risk_logit
from .label_process import ordered_pairs
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features
from .trees import _best_split


def quantize(raw, ix, bins=24):
    result = np.empty((raw.shape[1], len(raw)), dtype=np.int32)
    for start in range(0, raw.shape[1], 128):
        sub = raw[:, start : start + 128]
        cuts = np.quantile(sub[ix], np.arange(1, bins) / bins, axis=0)
        for j in range(sub.shape[1]):
            result[start + j] = np.searchsorted(cuts[:, j], sub[:, j], side="right")
    return result


def boost(x, p, y, offset, seed, depth, rate=0.055):
    rng = np.random.default_rng(seed)
    n, d = x.shape[1], x.shape[0]
    z = offset.copy()
    for step in range(320):
        # Both phases from one training group travel together. A different
        # subset supplies each tree's numerical leaf updates.
        draw = rng.permutation(p)
        fit = draw[:5600].ravel()
        update = draw[5600:].ravel()
        leaf = np.zeros(n, np.int32)
        prob = expit(z)
        g = y - prob
        h = prob * (1.0 - prob)
        for level in range(depth):
            cols = np.r_[rng.choice(d - 4, 32, replace=False), np.arange(d - 4, d)]
            sub = x[cols]
            j, cut = _best_split(
                sub[:, fit], leaf[fit], 2**level, g[fit], h[fit], 24, 4.0
            )
            leaf = 2 * leaf + (sub[j] > cut)
        num = np.bincount(leaf[update], g[update], minlength=2**depth)
        den = np.bincount(leaf[update], h[update], minlength=2**depth)
        z += rate * (num / (den + 4.0))[leaf]
        if step + 1 in (40, 100, 180, 320):
            yield step + 1, z.copy()


def run(d):
    tr = ordered_pairs(d, d.tr)
    raw, f = load_features(d)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    grad = np.load(OUT / "influence.npy", mmap_mode="r")
    x = np.vstack(
        [
            quantize(m, d.tr)
            for m in (
                raw,
                f,
                grad,
                np.column_stack([d.phase, d.x[:, 5], public, public * d.phase]),
            )
        ]
    )
    print("quantized", x.shape, flush=True)
    scores = {}
    values = {}
    peer = np.zeros(len(public))
    peer[tr] = public[tr[:, ::-1]]
    labels = np.zeros(len(public))
    labels[d.tr] = d.y[d.tr]
    for tag, rate, a, depth in (
        ("direct", 0.0, 0.0, 5),
        ("residual", 1.0, 0.0, 4),
        ("teacher", 0.9, 0.30, 5),
        ("consensus", 0.75, 0.2, 6),
    ):
        y = labels + (expit(peer) - labels) * np.where(d.phase < 0, a, 0.2 * a)
        b = rate * public
        for step, z in boost(x, tr, y, b, 1623, depth):
            key = f"{tag}_{step}"
            scores[key] = ledger(d, d.ca, z[d.ca])
            values[key] = z
            print(key, scores[key]["all"], scores[key]["early"], flush=True)
    choices = {m: max(scores, key=lambda k: scores[k][m]) for m in ("all", "early")}
    result = {"calibration": scores, "choice": choices, "holdout": {}}
    write(OUT / "forest.json", result)
    out = {}
    for name, key in choices.items():
        v = values[key]
        result["holdout"][name] = ledger(d, d.test, v[d.test])
        out[name + "_cal"] = v[d.ca]
        out[name + "_test"] = v[d.test]
    print(result["holdout"], flush=True)
    np.savez(
        OUT / "forest.npz",
        **out,
        digest=d.digest,
        cal_indices=d.ca,
        test_indices=d.test,
    )
    write(OUT / "forest.json", result)


if __name__ == "__main__":
    run(Data())
