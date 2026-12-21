"""Cross-fit the deployed V8 gate for V9 calibration, and audit within-phase ranking."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, softmax

from .chase_policy import fit
from .deep_gate import features_for, objective
from .deep_oof import folds
from .fusion import risk_logit
from .kernel8 import kernel
from .outside import transform
from .quiet_data import LEVEL
from .rank_policy import predict
from .refine import RESULTS, weights, write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features


def gate_oof(x, a, y, v, g, model):
    recipes = model["prior"]["recipes"]

    def base(tr, va):
        heads = [x[va, 25], x[va, 26]]
        for recipe in recipes:
            u = x[:, : len(recipe["names"])]
            r = fit(u[tr], y[tr], a[tr], v[tr] <= model["prior"]["cutoff"], recipe, {})
            heads.append(predict(u[va], a[va], r))
        return np.column_stack([*heads, x[va, 6]])

    z = np.empty(len(x))
    for k, (tr, va) in enumerate(folds(g)):
        h = np.empty((len(tr), 6))
        for j, l in folds(g[tr]):
            h[l] = base(tr[j], tr[l])
        f = features_for(h, a[tr], v[tr], model["prior"]["cutoff"])
        res = minimize(
            objective,
            np.zeros(48),
            args=(h, f, y[tr]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-11},
        )
        if not res.success:
            raise RuntimeError(res.message)
        h = base(tr, va)
        f = features_for(h, a[va], v[va], model["prior"]["cutoff"])
        z[va] = (softmax(f @ res.x.reshape(8, 6), axis=1) * h).sum(1)
        print("Nested gate", k, flush=True)
    return z


def ordered_bound(y, a, z):
    """Maximum wins over all interleavings of two strictly ordered subsequences.

    Each path appends either one early or one late row in ascending score order.
    Appending a positive wins against every preceding negative. Only the optimal
    count is kept. This uses local evaluation labels and cannot produce a model.
    """
    if not set(np.unique(a)) == {-1, 1}:
        raise ValueError("Need two sampling phases")

    def order(t):
        s = z[a == t]
        if len(np.unique(s)) != len(s):
            raise ValueError("Strictly ordered scores required")
        return y[a == t][np.argsort(s)].astype(np.int64)

    left, right = order(-1), order(1)
    neg = np.r_[0, np.cumsum(1 - right)]
    pos = np.r_[0, np.cumsum(right)]
    previous = np.zeros(len(right) + 1, dtype=np.int64)
    seen_neg = 0
    for label in left:
        seen_neg += 1 - label
        # dp[i,j] = max_k dp[i-1,k] + label*neg[k] + (pos[j]-pos[k])*seen_neg
        previous = (
            np.maximum.accumulate(previous + label * neg - pos * seen_neg)
            + pos * seen_neg
        )
    within = sum(int(u @ np.cumsum(1 - u)) for u in (left, right))
    total = int(y.sum()) * int((1 - y).sum())
    return float((within + previous[-1]) / total)


def decompose(y, a, z):
    result = {}
    for name, j, k in (
        ("early_early", -1, -1),
        ("early_late", -1, 1),
        ("late_early", 1, -1),
        ("late_late", 1, 1),
    ):
        pos = z[(a == j) & (y == 1)]
        neg = np.sort(z[(a == k) & (y == 0)])
        result[name] = float(
            (np.searchsorted(neg, pos) + np.searchsorted(neg, pos, side="right")).mean()
            / (2 * len(neg))
        )
    return result


def run(d):
    OUT.mkdir(exist_ok=True, parents=True)
    i = d.ca
    source = weights(RESULTS / "tangent_eval.pt")
    with np.load(OUT.parent / "context8/single_cal.npz") as s:
        if str(s["digest"]) != d.digest or not np.array_equal(s["indices"], i):
            raise ValueError("Changed inputs")
        x = s["x"]
    prior = gate_oof(x, d.phase[i], d.y[i], d.x[i, LEVEL], d.groups[i], source)
    h = source["tangent"]
    joint, _ = load_features(d)
    views = transform(joint[i], h["mu"].numpy(), h["sd"].numpy())
    gram = kernel(views, h["v"].numpy().astype(np.float32), "ntk")
    b = h["tail"]
    a = d.phase[i]
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    z = (
        gram @ h["base"].numpy()
        + a * (gram @ h["interaction"].numpy())
        + 0.18 * a * b[2]
        + b[3]
        + 0.23 * public[i] * (b[0] + b[1] * a)
    )
    cal = 0.7 * prior + 0.3 * z
    test = logit(np.load(OUT.parent / "context8/tangent_eval.npy")) - 0.2
    np.savez(
        OUT / "prior.npz",
        cal=cal,
        test=test,
        digest=d.digest,
        cal_indices=d.ca,
        test_indices=d.test,
    )
    m = d.test
    report = {
        "calibration": ledger(d, i, cal),
        "prior": ledger(d, m, test),
        "blocks": decompose(d.y[m], d.phase[m], test),
        "upper_within_order_fixed": ordered_bound(d.y[m], d.phase[m], test),
    }
    print(report, flush=True)
    write(OUT / "prior.json", report)


if __name__ == "__main__":
    run(Data())
