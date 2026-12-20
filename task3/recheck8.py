"""Grouped five-fold sensitivity check of a smaller, fixed context model."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from .anchor8 import weights
from .context8 import OUT, fit, matrix, pairs
from .deep_maps import cache
from .deep_oof import folds
from .domain7 import center
from .evaluation import metrics
from .outside import transform
from .refine import write
from .research import UPGRADE, Data
from .study8 import repeat
from .upgrade import compare


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    p = pairs(d, np.arange(len(d.y)))
    g = d.groups[p[:, 0]]
    y = d.y[p[:, 0]]
    base = np.load(UPGRADE / "public.npy")
    if not np.array_equal(y, d.y[p[:, 1]]):
        raise ValueError("Training labels disagree")
    public = logit(base[p].clip(1e-7, 1 - 1e-7)) @ np.array([0.2, 0.8])
    maps = cache(d)
    scores = []
    # This is a deliberately smaller study, independent of the calibration stack.
    for kind, mode, prior, l2 in (
        ("fusion", "unique", "recent", 0.025),
        ("native", "concat", None, 0.025),
        ("events", "unique", "mild", 0.025),
        ("joint", "unique", "flat", 0.1),
    ):
        raw = matrix(d, maps, p, kind, mode)
        w = weights(raw.shape[1], prior) if prior else 1.0
        z = np.full(len(y), np.nan)
        for tr, va in folds(g):
            norm = center(raw[tr])
            b = fit(transform(raw[tr], *norm) * w, y[tr], l2)
            z[va] = transform(raw[va], *norm) @ (b[:-1] * w) + b[-1]
        del raw
        print(kind, metrics(y, expit(z))["auroc"], flush=True)
        scores.append(z)
    pred = expit(0.9 * np.mean(scores, axis=0) + 0.1 * public + 0.2)
    models = {
        "public": base,
        "public_recent": repeat(expit(public), p),
        "four_readouts": repeat(pred, p),
    }
    report = {
        "seed": 77731,
        "scope": "Post-selection fixed four-readout context ensemble, training data only. Not the 20-minute runner or the calibration stack. Public encoders not retrained.",
        "folds": [],
        "pooled": {},
    }
    for _, va in folds(g):
        i = p[va].ravel()
        report["folds"].append(
            {name: metrics(d.y[i], v[i])["auroc"] for name, v in models.items()}
        )
    for name, v in models.items():
        report["pooled"][name] = metrics(d.y, v)
    print(report, flush=True)
    report["vs_public"] = compare(d.y, base, models["four_readouts"], d.groups)
    write(OUT / "recheck.json", report)


if __name__ == "__main__":
    run(Data())
