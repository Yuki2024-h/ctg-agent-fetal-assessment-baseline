"""Training-set study of observable and unobserved ten-minute evidence.

The matching routine has no access to record names, labels or manifests.
The two-view readouts are for research only, outside the single-window runner.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .data import fingerprints
from .deep_maps import CUTS, cache
from .domain7 import center
from .evaluation import metrics
from .outside import transform
from .refine import write
from .research import Data

OUT = Path("runs/task3/context8")
BLOCKS = {
    "native": (7, 8, 9, 10, 11, 12),
    "joint": (3, 4, 9, 11, 12, 15, 17, 18),
    "events": (3, 4, 5, 9, 11, 12),
    "wave": (7, 8, 9, 13, 14, 15),
    "fusion": (3, 9, 11, 12),
}


def match(waves):
    """Match unique oriented halves. Reject weak, ambiguous or chained overlaps."""
    waves = np.asarray(waves)
    if waves.ndim != 2 or waves.shape[1] != 4800:
        raise ValueError("Expected 20-minute recordings")
    start = defaultdict(list)
    end = defaultdict(list)
    for i, w in enumerate(waves):
        _, a, b = fingerprints(w)
        if a:
            start[a].append(i)
        if b:
            end[b].append(i)
    candidates = []
    count = np.zeros(len(waves), dtype=int)
    for key in end:
        if len(end[key]) != 1 or len(start.get(key, [])) != 1:
            continue
        i, j = end[key][0], start[key][0]
        if i != j and np.array_equal(waves[i, 2400:], waves[j, :2400]):
            count[[i, j]] += 1
            candidates.append((i, j))
    return np.asarray(
        [(i, j) for i, j in candidates if count[i] == count[j] == 1], dtype=int
    ).reshape(-1, 2)


def pairs(d, idx):
    p = idx[match(d.waves[idx])]
    if len(p) * 2 != len(idx) or np.any(d.groups[p[:, 0]] != d.groups[p[:, 1]]):
        raise ValueError("Training study requires complete, within-partition pairs")
    return p


def chronological(maps, features, kind, mode):
    """Keep the overlap once and preserve separate context effects at the seam."""
    parts = [features.reshape(len(maps) // 2, -1)]
    for k in BLOCKS[kind]:
        h = maps[:, CUTS[k] : CUTS[k + 1]].astype(np.float32)
        u, v = h[::2], h[1::2]
        left, m1 = np.split(u, 2, axis=-1)
        m2, right = np.split(v, 2, axis=-1)
        z = np.stack([left, 0.5 * (m1 + m2), right], 2)
        mean = z.mean(-1)
        sd = z.std(-1)
        stats = [mean, sd]
        if mode == "increments":
            stats.extend([np.diff(mean, axis=2), np.diff(sd, axis=2)])
        elif mode == "seam":
            # Only the middle ten minutes are present in both inputs.
            delta = m1 - m2
            stats.extend([delta.mean(-1), delta.std(-1)])
        elif mode == "context":
            stats = [
                h.mean(-1).reshape(len(u), -1),
                h.std(-1).reshape(len(u), -1),
                mean,
                sd,
            ]
        elif mode == "tails":
            minute = z.reshape(*z.shape[:-1], 10, 3).mean(-1)
            stats.extend([minute.min(-1), minute.max(-1)])
        elif mode == "concat":
            halves = h.reshape(len(h), -1, 2, 30)
            stats = [t.reshape(len(u), -1) for t in (halves.mean(-1), halves.std(-1))]
        elif mode != "unique":
            raise ValueError(mode)
        parts.extend(t.reshape(len(u), -1) for t in stats)
    return np.column_stack(parts).astype(np.float32)


def matrix(d, maps, p, kind, mode):
    rows = []
    for j in np.array_split(p, 1 + len(p) // 64):
        i = j.ravel()
        rows.append(chronological(maps[i], d.x[i], kind, mode))
    return np.vstack(rows)


def fit(h, y, penalty):
    def loss(b):
        z = (h @ b[:-1].astype(np.float32)).astype(float) + b[-1]
        g = (expit(z) - y) / len(y)
        return (
            np.mean(np.logaddexp(0, z) - y * z) + penalty * (b @ b),
            np.r_[h.T @ g.astype(np.float32), g.sum()] + 2 * penalty * b,
        )

    sol = minimize(
        loss,
        np.zeros(h.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 230, "ftol": 1e-8, "maxls": 50},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def auc(y, z):
    return metrics(y, expit(z))["auroc"]


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    tr, ca = [pairs(d, i) for i in (d.tr, d.ca)]
    maps = cache(d)
    result = {}
    logits = {}
    for kind, mode in [
        ("native", "concat"),
        ("native", "unique"),
        ("joint", "unique"),
        ("events", "unique"),
        ("wave", "unique"),
        ("fusion", "unique"),
        ("native", "increments"),
        ("native", "context"),
        ("native", "seam"),
        ("joint", "increments"),
        ("fusion", "tails"),
    ]:
        raw = matrix(d, maps, tr, kind, mode)
        mu, sd = center(raw)
        h = transform(raw, mu, sd)
        del raw
        v = transform(matrix(d, maps, ca, kind, mode), mu, sd)
        for l2 in (0.025, 0.10, 0.007):
            key = f"{kind}_{mode}_{l2}"
            b = fit(h, d.y[tr[:, 0]], l2)
            logits[key] = v @ b[:-1] + b[-1]
            result[key] = auc(d.y[ca[:, 0]], logits[key])
            np.savez(OUT / f"{key}.npz", mu=mu, sd=sd, b=b, digest=d.digest)
            print(key, round(result[key], 7), flush=True)
        del h, v
        write(OUT / "cal.json", result)
        np.savez(OUT / "context_cal.npz", pairs=ca, **logits)


if __name__ == "__main__":
    run(Data())
