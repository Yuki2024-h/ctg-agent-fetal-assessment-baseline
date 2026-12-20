"""Calibration-only checks for local sampling and amplitude sensitivity of the readout."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit

from .deep_maps import OUT, Readout
from .deep_readout import Predictor
from .evaluation import metrics
from .quiet_data import LEVEL, cutoff
from .refine import weights, write
from .research import Data


def perturb(x, mode, sign):
    if mode == "jitter":
        m = 7 * sign
        return x[:, np.arange(m, m + x.shape[1]).clip(0, x.shape[1] - 1)]
    ok = (x >= 50) & (x <= 210)
    if mode == "offset":
        return np.where(ok, x + 3 * sign, x)
    if mode == "gain":
        mu = (np.where(ok, x, 0).sum(1) / ok.sum(1).clip(1))[:, None]
        return np.where(ok, mu + (x - mu) * (1 + 0.08 * sign), x).astype(np.float32)
    raise ValueError(mode)


def run(d):
    ix = d.ca
    q = d.x[ix, LEVEL] <= cutoff(d)
    y = d.y[ix]
    a = d.phase[ix]
    model = Predictor(weights(OUT / "dev_joint.pt"))
    readout = Readout()
    with np.load(OUT / "cal.npz") as s:
        np.testing.assert_array_equal(ix, s["indices"])
        original = s["joint"]
    report = {}
    for mode in ("identity", "jitter", "offset", "gain"):
        variants = [original]
        if mode != "identity":
            for sign in (-1, 1):
                parts = []
                for j in np.array_split(ix, 1 + len(ix) // 32):
                    maps = readout.layers(perturb(d.waves[j], mode, sign))
                    parts.append(model.logits(maps, d.x[j], d.phase[j]))
                variants.append(np.concatenate(parts))
        p = expit(np.mean(variants, axis=0))
        report[mode] = {
            k: metrics(y[m], p[m])["auroc"]
            for k, m in (
                ("all", np.ones(len(y), bool)),
                ("quiet", q),
                ("early", a < 0),
                ("late", a > 0),
            )
        }
        print(mode, report[mode], flush=True)
        write(OUT / "views.json", report)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run(Data())
