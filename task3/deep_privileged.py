"""Leave-one-group-out kernel distillation. Only the teacher needs two views."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import get_lapack_funcs
from scipy.special import expit

from .deep_maps import CUTS, OUT, cache
from .evaluation import metrics
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data


def temporal(maps):
    # Per-stream trajectories on ten 2-minute intervals, local extremes and dynamics.
    h = maps.astype(np.float32)
    slots = h.reshape(len(h), -1, 10, 6).mean(-1)
    blocks = [
        slots[:, :, :5].mean(-1),
        slots[:, :, 5:].mean(-1),
        h.std(-1),
        slots.max(-1),
        slots.min(-1),
        np.abs(np.diff(slots, axis=-1)).mean(-1),
    ]
    return np.column_stack(blocks)


def gram(x, n):
    # Scale with training rows alone. Include linear, quadratic and Laplacian terms.
    q, mu, r = np.percentile(x[:n], [10, 50, 90], axis=0).astype(np.float32)
    z = transform(x, mu, np.where(r > q, (r - q) * 0.5, 1.0))
    norm = np.sqrt((z * z).sum(1) + 0.08 * z.shape[1])
    z = np.column_stack([z, np.full(len(z), np.sqrt(0.08 * z.shape[1]), np.float32)])
    z /= norm[:, None]
    k = z @ z[:n].T
    for i in range(0, len(k), 384):
        a = k[i : i + 384]
        a[:] = (
            0.45 * a + 0.25 * a**2 + 0.30 * np.exp(-2 * np.sqrt((1.0 - a).clip(min=0)))
        )
    np.fill_diagonal(k, 1.0)
    return k


def teacher_predictions(k, y, penalty):
    """Exact leave-one-out residuals for a fixed pair kernel and regularization."""
    n = len(y)
    b = np.array(k[:n], order="F", dtype=np.float32, copy=True)
    b.flat[:: n + 1] += penalty
    factor, lower = cho_factor(b, overwrite_a=True, check_finite=False)
    beta = cho_solve((factor, lower), y, check_finite=False)
    (spotri,) = get_lapack_funcs(("potri",), (factor,))
    inv, info = spotri(factor, lower=int(lower), overwrite_c=1)
    if info or np.min(inv.diagonal()) <= 0:
        raise ValueError("Inversion failed")
    return y - beta / inv.diagonal(), k[n:] @ beta


def student(k, targets, penalty):
    n = len(targets)
    b = np.array(k[:n], order="F", dtype=np.float32, copy=True)
    b.flat[:: n + 1] += penalty
    factor = cho_factor(b, overwrite_a=True, check_finite=False)
    return k[n:] @ cho_solve(factor, targets, check_finite=False)


def build(maps, x, idx, n):
    result = gram(x[idx], n)
    for a, b in ((2, 7), (9, 13), (15, 19)):
        features = np.vstack(
            [temporal(maps[j, CUTS[a] : CUTS[b]]) for j in np.array_split(idx, 100)]
        )
        result += gram(features, n)
        del features
        print("Processed streams", a, b, flush=True)
    return result * 0.25


def run(d):
    left = ordered_pairs(d, d.tr)
    # No held-out labels or other windows in student scoring.
    valid = d.ca
    n = len(left)
    y = 2 * d.y[left[:, 0]].astype(np.float32) - 1
    maps = cache(d)
    indices = [valid[d.phase[valid] == sign] for sign in (-1, 1)]
    if sum(map(len, indices)) != len(valid):
        raise ValueError("Phase not identified")
    kernels = [
        build(maps, d.x, np.r_[idx, mask], n)
        for idx, mask in zip(left.T, indices, strict=True)
    ]
    pair = 0.35 * kernels[0][:n] + 0.65 * kernels[1][:n]
    soft, _ = teacher_predictions(pair, y, 0.45)
    del pair
    targets = np.column_stack([y, 0.45 * y + 0.55 * soft.clip(-1, 1), soft.clip(-1, 1)])
    print("OOF teacher", metrics(d.y[left[:, 0]], expit(3 * soft)), flush=True)
    low = d.x[valid, LEVEL] <= cutoff(d)
    results = {}
    scores = {}
    for penalty in (0.12, 0.6, 2.4):
        z = np.empty((len(d.y), 3), np.float32)
        for k, i in zip(kernels, indices, strict=True):
            z[i] = student(k, targets, penalty)
        for name, column in zip(
            ("direct", "mixed", "distilled"), z[valid].T, strict=True
        ):
            key = f"{name}_{penalty}"
            scores[key] = column
            results[key] = {
                part: metrics(d.y[valid][m], expit(3 * column[m]))["auroc"]
                for part, m in (
                    ("all", np.ones(len(valid), bool)),
                    ("quiet", low),
                    ("early", d.phase[valid] < 0),
                    ("late", d.phase[valid] > 0),
                )
            }
            print(key, results[key], flush=True)
    np.savez(OUT / "privileged.npz", indices=valid, digest=d.digest, **scores)
    write(
        OUT / "privileged.json",
        {
            "teacher_train_loo": metrics(d.y[left[:, 0]], expit(3 * soft)),
            "calibration": results,
        },
    )


if __name__ == "__main__":
    run(Data())
