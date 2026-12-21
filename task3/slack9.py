"""Asymmetric pairwise ranking with the unavailable view only setting training margins."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .conditional9 import basis, design
from .context8 import fit
from .fusion import risk_logit
from .label_process import ordered_pairs
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger


def comparisons(y, a, other, seed):
    rng = np.random.default_rng(seed)

    def pairs(keep, size):
        return [rng.choice(np.flatnonzero(keep & (y == key)), size) for key in (1, 0)]

    pos, neg = [
        np.concatenate(v)
        for v in zip(
            pairs(a < 0, 32768), pairs(a > 0, 12288), pairs(a != 0, 16384), strict=True
        )
    ]
    delta = np.tanh((other[pos] - other[neg]) * 0.5)
    return pos, neg, delta


def objective(z, y, pairs, discount, focus):
    pos, neg, delta = pairs
    gap = z[neg] - z[pos]
    penalty = gap - discount * delta
    w = np.exp(-focus * delta**2)
    w /= w.sum()
    value = 0.45 * np.mean(np.logaddexp(0, z) - z * y) + 0.55 * np.dot(
        w, np.logaddexp(0, penalty)
    )
    grad = 0.45 * (expit(z) - y) / len(y)
    p = 0.55 * w * expit(penalty)
    grad += np.bincount(neg, p, minlength=len(y)) - np.bincount(
        pos, p, minlength=len(y)
    )
    return value, grad


def refine(x, y, pairs, b0, discount, focus):
    def loss(b):
        z = (x @ b[:-1].astype(np.float32)).astype(float) + b[-1]
        value, g = objective(z, y, pairs, discount, focus)
        penalty = 0.000015 * (b @ b) + 0.00001 * ((b - b0) @ (b - b0))
        grad = np.r_[x.T @ g.astype(np.float32), g.sum()]
        return value + penalty, grad + 0.00003 * b + 0.00002 * (b - b0)

    sol = minimize(
        loss,
        b0.copy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 210, "ftol": 2e-8, "maxls": 45},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def run(d):
    p = ordered_pairs(d, d.tr)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    tr = p.ravel()
    y = d.y[tr].astype(float)
    ix = np.r_[d.ca, d.test]
    other = public[p[:, ::-1]].ravel()
    comp = comparisons(y, d.phase[tr], other, 173)
    z = basis(d)
    report = {}
    scores = {}
    for alpha in (0.28, 0.55):
        h = design(z, d.phase, public, alpha)
        train = h[tr]
        b0 = fit(train, y, 0.000015)
        for margin, focus in (
            (0.0, 0.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.5),
            (0.0, -1.5),
            (0.7, 1.5),
            (-0.7, -1.5),
        ):
            b = refine(train, y, comp, b0, margin, focus)
            key = f"{alpha}_{margin}_{focus}"
            scores[key] = h[ix] @ b[:-1] + b[-1]
            report[key] = ledger(d, d.ca, scores[key][: len(d.ca)])
            print(key, report[key]["all"], report[key]["early"], flush=True)
        del train, h
    choice = {s: max(report, key=lambda k: report[k][s]) for s in ("all", "early")}
    choice["control"] = max(
        (k for k in report if k.endswith("_0.0_0.0")), key=lambda k: report[k]["all"]
    )
    result = {"calibration": report, "choice": choice, "holdout": {}}
    write(OUT / "slack.json", result)
    out = {}
    for name, k in choice.items():
        cal, test = np.split(scores[k], [len(d.ca)])
        out[name + "_test"] = test
        out[name + "_cal"] = cal
        result["holdout"][name] = ledger(d, d.test, test)
    print(result["holdout"], flush=True)
    np.savez(
        OUT / "slack.npz", **out, digest=d.digest, cal_indices=d.ca, test_indices=d.test
    )
    write(OUT / "slack.json", result)


if __name__ == "__main__":
    run(Data())
