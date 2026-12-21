"""Measure predictability of missing information inside the fit partition only."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .conditional9 import basis, design
from .deep_oof import folds
from .fusion import risk_logit
from .label_process import ordered_pairs
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT


def endpoints(waves, pair):
    # Raw disjoint endpoints. No centered filtering through the common segment.
    early, late = pair.T
    unseen = np.stack([waves[late, 2400:], waves[early, :2400]], axis=1).reshape(
        -1, 2400
    )
    valid = (unseen >= 50) & (unseen <= 210)
    n = valid.sum(1)
    mean = np.sum(np.where(valid, unseen, 0), axis=1) / n.clip(1)
    sd = np.sqrt(np.sum(np.where(valid, unseen - mean[:, None], 0) ** 2, 1) / n.clip(1))
    return n, mean, sd


def run(d):
    pair = ordered_pairs(d, d.tr)
    ix = pair.ravel()
    public = np.load(UPGRADE / "public.npy")
    actual = public[pair[:, ::-1]].ravel()
    count, avg, sd = endpoints(d.waves, pair)
    # Impute empty endpoints for fitting. Omit them from the two FHR summaries.
    targets = np.column_stack([actual, count / 2400.0, np.where(count, avg, 140.0), sd])
    z = design(basis(d)[ix], d.phase[ix], risk_logit(public[ix]), 0.35)
    x = np.column_stack([z, np.ones(len(z), np.float32)])
    pred = np.zeros_like(targets, dtype=float)
    for tr, va in folds(d.groups[ix]):
        h = x[tr]
        matrix = (h.T @ h).astype(float) + 0.12 * np.eye(h.shape[1])
        pred[va] = x[va] @ cho_solve(cho_factor(matrix), h.T @ targets[tr])
    pred[:, :2] = pred[:, :2].clip(0, 1)
    report: dict = {
        "scope": "Kernel ridge forecasts on fit groups only, 5-fold OOF, shared fit-only unsupervised landmark transform. No target passed to inference."
    }
    for name, phase in (("early", -1), ("late", 1)):
        row = {}
        for j, key in enumerate(
            ("partner_probability", "extra_coverage", "extra_mean", "extra_sd")
        ):
            valid = (d.phase[ix] == phase) & ((count > 0) if j >= 2 else True)
            t, p = targets[valid, j], pred[valid, j]
            row[key] = {
                "n": int(valid.sum()),
                "r2": float(1.0 - np.mean((p - t) ** 2) / t.var()),
                "r": float(np.corrcoef(t, p)[0, 1]),
                "mae": float(np.mean(abs(t - p))),
            }
        print(name, row, flush=True)
        report[name] = row
    write(OUT / "visibility.json", report)


if __name__ == "__main__":
    run(Data())
