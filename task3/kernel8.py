"""Local kernel corrections to evidence missing from a single record."""

from __future__ import annotations

import numpy as np
from scipy.special import logit

from .context8 import OUT, auc, fit
from .deep_context import build
from .deep_maps import cache
from .domain7 import center
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import UPGRADE, Data


def kernel(x, v, mode):
    xy = x @ v.T / x.shape[1]
    xx = (x**2).mean(1)[:, None]
    vv = (v**2).mean(1)[None, :]
    if mode == "matern":
        r = np.sqrt(np.maximum(xx + vv - 2 * xy, 0) * 3)
        return (1.0 + r) * np.exp(-r)
    if mode == "ntk":
        scale = np.sqrt((xx + 0.1) * (vv + 0.1))
        c = ((xy + 0.1) / scale).clip(-1.0, 1.0)
        return (
            scale * (np.sqrt(1 - c * c) + 2 * (np.pi - np.arccos(c)) * c) / (2 * np.pi)
        )
    if mode == "dot":
        return xy
    raise ValueError(mode)


def basis(h, anchors, mode):
    v = h[anchors]
    cov = kernel(v, v, mode)
    eig, vec = np.linalg.eigh(cov.astype(float))
    whitening = (vec / np.sqrt(eig.clip(0.003))).astype(np.float32)
    return np.vstack([kernel(m, v, mode) @ whitening for m in np.array_split(h, 32)])


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    idx = np.r_[d.tr, d.ca, d.test]
    n, c = len(d.tr), len(d.ca)
    maps = cache(d)
    raw = build(d, maps, idx)
    h = transform(raw, *center(raw[:n]))
    del raw, maps
    fixed = np.random.default_rng(1751).choice(n, 1280, replace=False)
    a = d.phase[idx]
    public = logit(np.load(UPGRADE / "public.npy")[idx].clip(1e-6, 1 - 1e-6))
    results = {}
    values = {}
    for mode in ("dot", "matern", "ntk"):
        z = basis(h, fixed, mode)
        for share in (0.35, 1.0):
            # Phase interaction operates only on local kernel coordinates.
            x = np.column_stack(
                [z, share * a[:, None] * z, 0.23 * public, 0.23 * public * a, 0.18 * a]
            ).astype(np.float32)
            for l2 in (0.000015, 0.0001, 0.0006):
                b = fit(x[:n], d.y[d.tr], l2)
                pred = x[n:] @ b[:-1] + b[-1]
                key = f"{mode}_{share}_{l2}"
                results[key] = auc(d.y[d.ca], pred[:c])
                values[key] = pred[c:]
                print(key, results[key], flush=True)
    choice = max(results, key=lambda k: results[k])
    control = max((k for k in results if k.startswith("dot")), key=lambda k: results[k])
    report = {
        "calibration": results,
        "choice": choice,
        "linear": control,
        "holdout": {},
    }
    q = d.x[d.test, LEVEL] <= cutoff(d)
    prior = logit(np.load(OUT.parent / "deep/gate.npy")) - 0.2
    for name, z in (
        ("linear", values[control]),
        ("choice", values[choice]),
        ("shrinkage", 0.7 * prior + 0.3 * values[choice]),
        ("kernel_change", prior + 0.5 * (values[choice] - values[control])),
    ):
        report["holdout"][name] = {
            k: auc(d.y[d.test][m], z[m])
            for k, m in (
                ("all", np.ones(len(q), bool)),
                ("quiet", q),
                ("early", a[-len(q) :] < 0),
                ("late", a[-len(q) :] > 0),
            )
        }
    print(report["holdout"], flush=True)
    write(OUT / "kernel.json", report)


if __name__ == "__main__":
    run(Data())
