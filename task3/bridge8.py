"""Cross-fit missing-window evidence for single-record prediction."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.special import expit

from .context8 import OUT, auc, fit, matrix
from .deep_context import build
from .deep_maps import cache
from .deep_oof import folds
from .domain7 import center
from .hard import global_design
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data


def teacher(raw, labels, groups):
    # Estimate contribution of each time slot by replacing all other normalized
    # features with their train-fold median. The shared slot is counted once.
    pred = np.zeros((len(raw), 4))
    for tr, va in folds(groups):
        norms = center(raw[tr])
        h = transform(raw[tr], *norms)
        b = fit(h, labels[tr], 0.10)
        z = transform(raw[va], *norms) * b[:-1]
        pred[va, 0] = b[-1] + z.sum(1)
        pred[va, 1:] = z[:, 678:].reshape(len(va), -1, 3).sum(1)
        pred[va, 1] += z[:, :339].sum(1)
        pred[va, 3] += z[:, 339:678].sum(1)
    return pred


def policies(y, slots):
    total, first, _, last = slots.T
    smooth = expit(total * 1.35)
    # No neighboring window is available when the student is evaluated.
    # Remove the unavailable evidence, or shrink labels to the teacher.
    observed = expit(1.35 * np.column_stack([total - last, total - first]))
    truth = np.repeat(y[:, None], 2, axis=1).astype(float)
    yield "hard", truth
    yield "teacher", 0.4 * truth + 0.6 * smooth[:, None]
    yield "early", np.column_stack([0.35 * y + 0.65 * smooth, y])
    yield "visible", 0.65 * truth + 0.35 * observed
    # Orthogonalize the unpredictable part instead of treating surprising
    # labels as annotation errors. Keep the average signal scale comparable.
    for w in (0.25, 0.6, 1.0):
        yield f"innovation_{w}", (truth + w * (observed - smooth[:, None])).clip(0, 1)
    yield "partial", np.column_stack([0.4 * y + 0.3 * observed[:, 0] + 0.3 * smooth, y])


def run(d, full=False):
    OUT.mkdir(exist_ok=True, parents=True)
    maps = cache(d)
    tr = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr)
    y = d.y[tr[:, 0]].astype(float)
    raw = matrix(d, maps, tr, "fusion", "unique")
    predictions = teacher(raw, y, d.groups[tr[:, 0]])
    print("Paired teacher OOF", auc(y, predictions[:, 0]), flush=True)
    del raw
    ix = tr.ravel()
    raw = build(d, maps, ix)
    norms = center(raw)
    h = global_design(transform(raw, *norms), d.phase[ix])
    del raw
    v = None
    if not full:
        v = global_design(transform(build(d, maps, d.ca), *norms), d.phase[d.ca])
    q = d.x[d.ca, LEVEL] <= cutoff(d)
    a = d.phase[d.ca]
    report = {}
    outputs = {}
    for name, target in policies(y, predictions):
        if full and name not in ("visible", "teacher"):
            continue
        b = fit(h[:, :-1], target.ravel(), 0.025)
        prefix = "full" if full else "dev"
        torch.save(
            {
                "center": torch.from_numpy(norms[0]),
                "scale": torch.from_numpy(norms[1]),
                "beta": torch.from_numpy(b),
                "digest": d.digest,
            },
            OUT / f"{prefix}_bridge_{name}.pt",
        )
        if v is None:
            continue
        z = v @ b
        outputs[name] = z
        report[name] = {
            k: auc(d.y[d.ca][m], z[m])
            for k, m in (
                ("all", np.ones(len(z), bool)),
                ("quiet", q),
                ("early", a < 0),
                ("late", a > 0),
            )
        }
        print(name, report[name], flush=True)
        write(OUT / "bridge.json", report)
    if not full:
        np.savez(OUT / "bridge_cal.npz", indices=d.ca, **outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run(Data(), args.full)
