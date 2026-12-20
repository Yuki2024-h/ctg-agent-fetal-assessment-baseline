"""Test whether soft context labels transfer better through a nonlinear readout."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from .bridge8 import teacher
from .context8 import OUT, auc, fit, matrix, pairs
from .deep_context import build
from .deep_maps import cache
from .domain7 import center
from .fusion import risk_logit
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import RESULTS, weights, write
from .research import UPGRADE, Data
from .stack8 import aligned
from .tangent8 import kernel


def targets(d, maps):
    tr = pairs(d, d.tr)
    h = matrix(d, maps, tr, "fusion", "unique")
    t = teacher(h, d.y[tr[:, 0]], d.groups[tr[:, 0]])
    prob = expit(1.35 * t[:, 0])
    soft = np.empty(len(d.tr))
    soft[aligned(d.tr, tr)] = prob[:, None]
    hard = d.y[d.tr]
    early = d.phase[d.tr] < 0
    return {
        "hard": hard,
        "uniform": 0.65 * hard + 0.35 * soft,
        "asymmetric": np.where(early, 0.5 * hard + 0.5 * soft, hard),
        "confidence": np.where(abs(soft - 0.5) > 0.32, 0.75 * hard + 0.25 * soft, hard),
    }


def run(d):
    maps = cache(d)
    targets_by_name = targets(d, maps)
    ix = np.r_[d.tr, d.ca, d.test]
    n, c = len(d.tr), len(d.ca)
    state = weights(RESULTS / "tangent_eval.pt")["tangent"]
    v = state["v"].numpy().astype(np.float32)
    raw = build(d, maps, ix)
    h = transform(raw, *center(raw[:n]))
    del raw, maps
    eig, vec = np.linalg.eigh(kernel(v, v, "ntk").astype(float))
    whitening = (vec / np.sqrt(eig.clip(0.003))).astype(np.float32)
    z = np.vstack([kernel(m, v, "ntk") @ whitening for m in np.array_split(h, 45)])
    del h
    a = d.phase[ix]
    u = risk_logit(np.load(UPGRADE / "public.npy"))[ix]
    report = {}
    values = {}
    for interaction in (0.15, 0.35, 0.65):
        x = np.column_stack(
            [z, interaction * z * a[:, None], 0.23 * u, 0.23 * u * a, 0.18 * a]
        ).astype(np.float32)
        for name, y in targets_by_name.items():
            for penalty in (0.000015, 0.00004):
                key = f"{name}_{interaction}_{penalty}"
                b = fit(x[:n], y, penalty)
                score = x[n:] @ b[:-1] + b[-1]
                report[key] = auc(d.y[d.ca], score[:c])
                values[key] = score[c:]
                print(key, report[key], flush=True)
    choice = max(
        (k for k in report if not k.startswith("hard")), key=lambda k: report[k]
    )
    control = max((k for k in report if k.startswith("hard")), key=lambda k: report[k])
    target = {
        "calibration": report,
        "choice": choice,
        "control": control,
        "holdout": {},
    }
    prior = logit(np.load(OUT.parent / "deep/gate.npy")) - 0.2
    q = d.x[d.test, LEVEL] <= cutoff(d)
    for name in (control, choice):
        s = values[name]
        for kind, p in (("direct", s), ("blend", 0.7 * prior + 0.3 * s)):
            target["holdout"][name + "_" + kind] = {
                k: auc(d.y[d.test][m], p[m])
                for k, m in (
                    ("all", np.ones(len(q), bool)),
                    ("quiet", q),
                    ("early", a[-len(q) :] < 0),
                    ("late", a[-len(q) :] > 0),
                )
            }
    print(target["holdout"], flush=True)
    write(OUT / "posterior.json", target)


if __name__ == "__main__":
    run(Data())
