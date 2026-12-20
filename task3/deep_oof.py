"""Sensitivity check on all training groups with a fixed direct-readout recipe."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .coupling import train
from .deep_maps import OUT, cache
from .deep_readout import Predictor, describe
from .evaluation import metrics
from .quiet_data import LEVEL
from .refine import read, write
from .research import UPGRADE, Data
from .upgrade import compare


def folds(groups):
    blocks = np.array_split(
        np.random.default_rng(77731).permutation(np.unique(groups)), 5
    )
    for block in blocks:
        valid = np.isin(groups, block)
        yield np.flatnonzero(~valid), np.flatnonzero(valid)


def run(d):
    ref = read(UPGRADE / "reference.json")
    if ref["wave_sha256"] != d.digest:
        raise ValueError("Reference set changed")
    baseline = np.load(UPGRADE / "public.npy")
    maps = cache(d)
    del d.waves, d.tokens
    z = np.full(len(d.y), np.nan)
    low = np.empty(len(z), bool)
    report = {
        "scope": "Post-selection five-fold cross-fit of the fixed joint readout only. The public encoders are not refit and may have seen the data.",
        "fold_seed": 77731,
        "folds": [],
    }
    indices = np.arange(len(z))
    x = np.vstack(
        [describe(maps[i], d.x[i], "joint") for i in np.array_split(indices, 240)]
    )
    for fit, valid in folds(d.groups):
        state = train(x[fit], d.y[fit], d.phase[fit])
        model = Predictor({**state, "kind": "joint"})
        z[valid] = np.concatenate(
            [
                model.logits(maps[i], d.x[i], d.phase[i])
                for i in np.array_split(valid, 48)
            ]
        )
        low[valid] = d.x[valid, LEVEL] <= np.median(d.x[fit, LEVEL])
        record = {
            "windows": len(valid),
            "groups": len(np.unique(d.groups[valid])),
            "public_auc": metrics(d.y[valid], baseline[valid])["auroc"],
            "joint_auc": metrics(d.y[valid], expit(z[valid]))["auroc"],
        }
        report["folds"].append(record)
        print("Grouped fold", record, flush=True)
    if not np.isfinite(z).all():
        raise ValueError("Incomplete out-of-fold predictions")
    del maps, x
    for name, m in (("all", np.ones(len(z), bool)), ("quiet", low)):
        p = expit(z[m] + 0.20)
        y = d.y[m]
        report[name] = {
            "windows": len(p),
            "public": metrics(y, baseline[m]),
            "joint": metrics(y, p),
            "vs_public": compare(y, baseline[m], p, d.groups[m]),
        }
        print(name, report[name], flush=True)
    write(OUT / "oof.json", report)


if __name__ == "__main__":
    run(Data())
