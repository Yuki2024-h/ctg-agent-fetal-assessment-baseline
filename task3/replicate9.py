"""Five-way source-group check of the missing-risk student against its direct control."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .conditional9 import design
from .deep_oof import folds
from .domain7 import center
from .evaluation import metrics
from .fusion import risk_logit
from .kernel8 import kernel
from .label_process import ordered_pairs
from .normal9 import fit_heads, quadrature
from .outside import transform
from .quiet_data import LEVEL
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, load_features
from .tangent8 import landmarks
from .upgrade import compare


def crossfit(d, raw, public, tr, va):
    # No feature normalization or landmark generation uses evaluation windows.
    pair = ordered_pairs(d, tr)
    ix = pair.ravel()
    params = center(raw[tr])
    x = transform(raw[tr], *params)
    v = landmarks(x, 1280)
    eig, vec = np.linalg.eigh(kernel(v, v, "ntk").astype(float))
    proj = (vec / np.sqrt(eig.clip(0.003))).astype(np.float32)
    z = np.vstack([kernel(u, v, "ntk") @ proj for u in np.array_split(x, 32)])
    del x
    positions = np.searchsorted(tr, ix)
    if not np.array_equal(tr[positions], ix):
        raise ValueError("Unsorted fold")
    h = design(z[positions], d.phase[ix], public[ix], 0.35)
    del z
    state = fit_heads(h, d.y[ix], d.phase[ix], public[pair[:, ::-1]].ravel(), proj)
    del h
    a = d.phase[va]
    ka = kernel(transform(raw[va], *params), v, "ntk")
    tail = np.column_stack(
        [0.23 * public[va], 0.23 * public[va] * a, 0.18 * a, np.ones_like(a)]
    ).astype(np.float32)
    offsets = (
        ka @ state["common"].numpy()
        + a[:, None] * (ka @ state["phase"].numpy())
        + tail @ state["tail"].numpy()
    )
    return expit(offsets[:, 0] + 0.2), expit(
        quadrature(offsets, a, state["impact"].numpy()) + 0.2
    )


def run(d):
    raw, _ = load_features(d)
    base = np.load(UPGRADE / "public.npy")
    p = risk_logit(base)
    direct, student = np.full((2, len(p)), np.nan)
    low = np.zeros(len(p), bool)
    report = {
        "scope": "Post-selection cross-fitting of two readouts, not the deployed ensemble. Frozen public encoders.",
        "seed": 77731,
        "folds": [],
    }
    for tr, va in folds(d.groups):
        direct[va], student[va] = crossfit(d, raw, p, tr, va)
        low[va] = d.x[va, LEVEL] <= np.median(d.x[tr, LEVEL])
        row = {
            k: metrics(d.y[va], v[va])["auroc"]
            for k, v in (("public", base), ("direct", direct), ("student", student))
        }
        report["folds"].append(row)
        print(row, flush=True)
    for label, m in (
        ("all", np.ones(len(p), bool)),
        ("early", d.phase < 0),
        ("late", d.phase > 0),
        ("quiet", low),
    ):
        report[label] = {
            k: metrics(d.y[m], v[m])
            for k, v in (("public", base), ("direct", direct), ("student", student))
        }
        print(label, [v["auroc"] for v in report[label].values()], flush=True)
    for label, m in (("all", np.ones(len(p), bool)), ("early", d.phase < 0)):
        report[label]["student_vs_direct"] = compare(
            d.y[m], direct[m], student[m], d.groups[m]
        )
    write(OUT / "replicate.json", report)


if __name__ == "__main__":
    run(Data())
