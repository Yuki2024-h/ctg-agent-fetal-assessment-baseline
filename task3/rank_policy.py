"""Compare single-window rankings on group-disjoint calibration folds."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .evaluation import metrics
from .fusion import adjusted_margin
from .rank_scores import CONTROLS, MAIN, NEW, OLD, SHIFTED
from .refine import matrix
from .upgrade import candidate
from .verify_quiet import true_at_budget

# All operating points, including the default, are inherited unchanged from V4.
ROUTES = {
    "focus": ((), False, "logistic"),
    "focus_average": ((), True, "logistic"),
    "proposed": (MAIN, True, "logistic"),
    "controls": (CONTROLS, True, "logistic"),
    "unaveraged": (NEW, False, "logistic"),
    "averaged": (NEW, True, "logistic"),
    "rank": (NEW, True, "pairwise"),
    "phase_rank": (NEW, True, "phase"),
}


def pairwise(x, y, a, phase):
    """Regularized ranking with optional phase-dependent deviations from common weights."""
    rng = np.random.default_rng(485)
    pos, neg = [rng.choice(np.flatnonzero(y == k), 32768) for k in (1, 0)]
    d = x.shape[1]
    # Offset and slope of the common predictor are anchored by the pointwise term.
    design = np.column_stack([x, np.ones(len(x))])
    if phase:
        design = np.column_stack([design, design * a[:, None]])
    penalty = np.r_[np.full(d, 0.008), 0.0]
    if phase:
        penalty = np.r_[penalty, np.full(d, 0.095), 0.05]

    def loss(beta):
        z = design @ beta
        gap = z[pos] - z[neg]
        value = 0.4 * (np.logaddexp(0, z) - y * z).mean() + 0.6 * np.logaddexp(0, -gap).mean()
        grad = 0.4 * (expit(z) - y) / len(z)
        err = 0.6 * expit(-gap) / len(gap)
        grad += np.bincount(neg, err, minlength=len(z)) - np.bincount(pos, err, minlength=len(z))
        return value + penalty @ (beta * beta), design.T @ grad + 2 * penalty * beta

    fit = minimize(
        loss,
        np.zeros(len(penalty)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, 3)] * d + [(-3, 3)] * (len(penalty) - d),
        options={"maxiter": 250},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[: d + 1], fit.x[d + 1 :] if phase else None


def columns(scores, recipe):
    return matrix(
        scores, [k + "_avg" if recipe["average"] and k in SHIFTED else k for k in recipe["names"]]
    )


def fit_route(scores, y, a, keep, name):
    new, average, rule = ROUTES[name]
    recipe = {"names": list(OLD + new), "average": average, "rule": rule}
    x = columns(scores, recipe)[keep]
    if rule == "logistic":
        beta, correction = candidate(x, y[keep], a[keep])
        recipe["correction"] = correction.tolist()
    else:
        beta, deviation = pairwise(x, y[keep], a[keep], rule == "phase")
        recipe["correction"] = [0.0, 0.0]
        if deviation is not None:
            recipe["phase_blend"] = deviation.tolist()
    recipe["blend"] = beta.tolist()
    return recipe


def predict(x, a, recipe):
    beta = np.asarray(recipe["blend"])
    z = adjusted_margin(x @ beta[:-1] + beta[-1], a, recipe["correction"])
    if recipe.get("phase_blend") is not None:
        extra = np.asarray(recipe["phase_blend"])
        z += a * (x @ extra[:-1] + extra[-1])
    return z


def ordering(y, z, low):
    # Top half overall, top fifth for low variability, fixed before holdout scoring.
    result = {}
    for name, mask, share in (("all", np.ones(len(y), bool), 0.5), ("quiet", low, 0.2)):
        n = max(1, round(mask.sum() * share))
        s, t = z[mask], y[mask]
        result[name] = {
            "auroc": metrics(t, expit(s))["auroc"],
            "k": n,
            "precision_at_k": true_at_budget(t, s, n) / n,
        }
    return result


def utility(r):
    return (
        0.75 * r["all"]["auroc"]
        + 0.20 * r["quiet"]["auroc"]
        + 0.025 * (r["all"]["precision_at_k"] + r["quiet"]["precision_at_k"])
    )


def select(scores, y, a, g, low):
    oof = {k: np.zeros(len(y)) for k in ROUTES}
    for fold in np.array_split(np.random.default_rng(5).permutation(np.unique(g)), 5):
        valid = np.isin(g, fold)
        for name in ROUTES:
            recipe = fit_route(scores, y, a, ~valid, name)
            oof[name][valid] = predict(columns(scores, recipe)[valid], a[valid], recipe)
    cv = {key: ordering(y, z, low) for key, z in oof.items()}
    allowed = [key for key, r in cv.items() if r["all"]["auroc"] >= cv["focus"]["all"]["auroc"]]
    choice = max(allowed, key=lambda k: utility(cv[k]))
    return choice, cv, fit_route(scores, y, a, np.ones(len(y), bool), choice)
