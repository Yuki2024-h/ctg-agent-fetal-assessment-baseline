"""Copula and tail kernels with continuous targets conditioned on training pairs."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, ndtri

from .context8 import fit
from .domain7 import center
from .fusion import risk_logit
from .impulse9 import kernel_features
from .label_process import ordered_pairs
from .outside import transform
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features

Q = np.array(
    [
        0.002,
        0.01,
        0.03,
        0.08,
        0.15,
        0.25,
        0.35,
        0.5,
        0.65,
        0.75,
        0.85,
        0.92,
        0.97,
        0.99,
        0.998,
    ]
)


def copula(x, cuts):
    # Use the midpoint of each tied quantile. No batch statistics at prediction.
    y = np.empty_like(x)
    reference = ndtri(Q)
    for i, col in enumerate(x.T):
        points, first, count = np.unique(
            cuts[:, i], return_index=True, return_counts=True
        )
        rank = 0.5 * (reference[first] + reference[first + count - 1])
        y[:, i] = np.interp(col, points, rank)
    return y


def transfer(d):
    p = ordered_pairs(d, d.tr)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    y = d.y[d.tr].astype(float)
    # Soft targets from the complementary record, only on the training split.
    peer = np.zeros(len(public))
    peer[p] = public[p[:, ::-1]]
    early = d.phase[d.tr] < 0
    adj = np.where(early, 0.22, 0.06)
    return {"direct": y, "soft": y + adj * (expit(peer[d.tr]) - y)}


def run(d):
    raw, _ = load_features(d)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    ix = np.r_[d.ca, d.test]
    targets = transfer(d)
    tr = d.tr
    a = d.phase
    cuts = np.quantile(raw[tr], Q, axis=0)
    h = copula(raw, cuts)
    del cuts
    scores = {}
    models = {}
    for name in ("copula", "residual", "log", "quadratic"):
        if name == "copula":
            z = kernel_features(h, tr, 1024)
        elif name == "quadratic":
            v = transform(raw, *center(raw[tr]))
            bh = v[tr]
            e, axes = np.linalg.eigh(bh.T @ bh / len(bh))
            u = v @ axes[:, -40:] / np.sqrt(e[-40:])
            j, k = np.triu_indices(40)
            square = u[:, j] * u[:, k]
            z = np.column_stack(
                [kernel_features(v, tr, 1024), 0.006 * square.clip(-4, 4)]
            )
            del square, bh, v
        else:
            t = transform(raw, *center(raw[tr]))
            if name == "log":
                t = np.sign(t) * np.log1p(6 * abs(t)) * 0.65
            else:
                t = h + 0.7 * (h - t)
            z = kernel_features(t, tr, 1024)
            del t
        for scale, l2 in ((0.18, 0.000012), (0.35, 0.000025), (0.55, 0.00005)):
            x = np.column_stack(
                [z, scale * z * a[:, None], 0.24 * public, 0.24 * a * public, 0.18 * a]
            ).astype(np.float32)
            train = x[tr]
            for target in ("direct", "soft"):
                b = fit(train, targets[target], l2)
                pred = x[ix] @ b[:-1] + b[-1]
                key = f"{name}_{scale}_{target}"
                models[key] = pred
                scores[key] = ledger(d, d.ca, pred[: len(d.ca)])
                print(key, scores[key]["all"], scores[key]["early"], flush=True)
            del train, x
        del z
    choices = {t: max(scores, key=lambda k: scores[k][t]) for t in ("all", "early")}
    result = {"calibration": scores, "choices": choices, "holdout": {}}
    write(OUT / "copula.json", result)
    data = {}
    for label, k in choices.items():
        v = models[k]
        data[label + "_cal"] = v[: len(d.ca)]
        data[label + "_test"] = v[len(d.ca) :]
        result["holdout"][label] = ledger(d, d.test, v[len(d.ca) :])
    np.savez(
        OUT / "copula.npz",
        **data,
        digest=d.digest,
        cal_indices=d.ca,
        test_indices=d.test,
    )
    print(result["holdout"], flush=True)
    write(OUT / "copula.json", result)


if __name__ == "__main__":
    run(Data())
