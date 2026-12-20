"""Learn a single-record mixture using paired training targets and phase-specific temperature."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .context8 import OUT, auc
from .deep_gate import features_for
from .deep_oof import folds
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data
from .stack8 import aligned
from .study8 import repeat


def compute(x, a, v, recipe):
    h = x[:, recipe["cols"]]
    f = features_for(h, a, v, recipe["threshold"])
    temp = recipe["temp"]
    z = (softmax(f @ np.asarray(recipe["weights"]), axis=1) * h).sum(1)
    return np.exp(temp[0] + temp[1] * a) * z + temp[2]


def train(h, f, y, teacher, a, shrink, mix):
    # The unseen late period carries more signal, so transfer more to the early view.
    u = mix * np.where(a < 0, 1.0, 0.45)
    target = y * (1 - u) + teacher * u

    def objective(b):
        beta = b[:-3].reshape(f.shape[1], h.shape[1])
        w = softmax(f @ beta, axis=1)
        z = (w * h).sum(1)
        slope = np.exp(b[-3] + a * b[-2])
        r = z * slope + b[-1]
        err = (expit(r) - target) / len(y)
        partial = (err * slope)[:, None] * w * (h - z[:, None])
        penalty = np.full(len(b), shrink)
        penalty[-3:] = np.array([0.03, 0.05, 0.12])
        loss = np.mean(np.logaddexp(0, r) - r * target) + penalty @ (b * b)
        grad = np.r_[
            (f.T @ partial).ravel(), err @ (z * slope), err @ (a * z * slope), err.sum()
        ]
        return loss, grad + 2 * penalty * b

    sol = minimize(
        objective,
        np.zeros(f.shape[1] * h.shape[1] + 3),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return {
        "weights": sol.x[:-3].reshape(f.shape[1], -1).tolist(),
        "temp": sol.x[-3:].tolist(),
    }


def run(d):
    with np.load(OUT / "single_cal.npz") as data:
        if str(data["digest"]) != d.digest or not np.array_equal(data["indices"], d.ca):
            raise ValueError("Stale input")
        x = data["x"]
    with np.load(OUT / "context_cal.npz") as src:
        p = src["pairs"]
        z = np.mean(
            [
                src[k]
                for k in (
                    "native_concat_0.025",
                    "fusion_unique_0.1",
                    "events_unique_0.1",
                )
            ],
            axis=0,
        )
        teacher = expit(1.3 * repeat(z, aligned(d.ca, p)))
    c = cutoff(d)
    y = d.y[d.ca]
    a = d.phase[d.ca]
    v = d.x[d.ca, LEVEL]
    recipes = {}
    metrics = {}
    for name, cols in (
        ("core", [6, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31]),
        ("all", list(range(x.shape[1]))),
        ("hierarchy", [0, 1, 2, 6, 11, 16, 22, 23, 24, 25, 27, 29]),
    ):
        h = x[:, cols]
        f = features_for(h, a, v, c)
        for reg in (0.00015, 0.0008, 0.003):
            for mix in (0.0, 0.35, 0.7):
                key = f"{name}_{reg}_{mix}"
                pred = np.empty(len(y))
                for tr, va in folds(d.groups[d.ca]):
                    r = train(h[tr], f[tr], y[tr], teacher[tr], a[tr], reg, mix)
                    pred[va] = compute(
                        x[va], a[va], v[va], {**r, "threshold": c, "cols": cols}
                    )
                metrics[key] = auc(y, pred)
                recipes[key] = {
                    "threshold": c,
                    "cols": cols,
                    **train(h, f, y, teacher, a, reg, mix),
                }
        print(
            name,
            max((v, k) for k, v in metrics.items() if k.startswith(name)),
            flush=True,
        )
    choice = max(metrics, key=lambda k: metrics[k])
    best_control = max(
        (k for k in metrics if k.endswith("_0.0")), key=lambda k: metrics[k]
    )
    best_transfer = max(
        (k for k in metrics if not k.endswith("_0.0")), key=lambda k: metrics[k]
    )
    result = {
        "calibration_oof": metrics,
        "choice": choice,
        "control": best_control,
        "transfer": best_transfer,
        "recipe": recipes[choice],
        "holdout": {},
    }
    write(OUT / "transfer_frozen.json", result)
    with np.load(OUT / "single_test.npz") as data:
        if str(data["digest"]) != d.digest or not np.array_equal(
            data["indices"], d.test
        ):
            raise ValueError("Stale input")
        x = data["x"]
    a = d.phase[d.test]
    v = d.x[d.test, LEVEL]
    for k in (best_control, best_transfer):
        z = compute(x, a, v, recipes[k])
        result["holdout"][k] = {
            n: auc(d.y[d.test][i], z[i])
            for n, i in (
                ("all", np.ones(len(z), bool)),
                ("quiet", v <= c),
                ("early", a < 0),
                ("late", a > 0),
            )
        }
        if k == choice:
            np.save(OUT / "transfer.npy", expit(z + 0.2))
    print(result["holdout"], flush=True)
    write(OUT / "transfer.json", result)


if __name__ == "__main__":
    run(Data())
