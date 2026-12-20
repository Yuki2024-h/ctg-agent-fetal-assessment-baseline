"""Predeclare low-variability routing and estimate the component weights out of fold."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .evaluation import metrics
from .refine import margin, matrix
from .upgrade import candidate

BASE = (
    "trees",
    "temporal",
    "patch",
    "event_trees",
    "evidence_net",
    "interval_net",
    "public_native",
    "ssl",
    "distill",
    "noise",
    "trajectory",
)
JOINT = (*BASE, "mil", "latent")
PAIRED = (*JOINT, "mil_control", "latent_control")
ROUTES = {
    "v3": (BASE, ()),
    "mil": ((*BASE, "mil"), ()),
    "latent": ((*BASE, "latent"), ()),
    "joint": (JOINT, ()),
    "routed": (JOINT, JOINT),
    "binary": (JOINT, (*JOINT, "simple")),
    "regime": (JOINT, (*JOINT, "specialist")),
    "controls": ((*BASE, "mil_control", "latent_control"), ()),
    "paired": (PAIRED, ()),
    "paired_specialist": (PAIRED, (*PAIRED, "simple", "specialist")),
}


def sides(y, z, quiet):
    p = expit(z)
    return {
        key: metrics(y[ids], p[ids])
        for key, ids in (("all", np.ones(len(y), bool)), ("quiet", quiet), ("active", ~quiet))
    }


def estimate(scores, y, groups, a, quiet):
    # All folds keep the two overlapping records together. Refit v3 as well.
    outputs = {name: np.zeros(len(y)) for name in ROUTES}
    for fold in np.array_split(np.random.default_rng(5).permutation(np.unique(groups)), 5):
        valid = np.isin(groups, fold)
        cache = {}

        def predict(keys, local, mask=valid, memo=cache):
            if (keys, local) not in memo:
                fit = (~mask) & quiet if local else ~mask
                x = matrix(scores, keys)
                params = candidate(x[fit], y[fit], a[fit])
                memo[keys, local] = margin(x[mask], a[mask], *params)
            return memo[keys, local]

        for name, (shared, local) in ROUTES.items():
            z = predict(shared, False).copy()
            if local:
                q = quiet[valid]
                z[q] = 0.5 * (z[q] + predict(local, True)[q])
            outputs[name][valid] = z
    return outputs


def ranking(summary):
    # Selection emphasizes quiet-window ordering without tuning a decision threshold.
    return sum(
        w * (summary[k]["auroc"] - summary[k]["brier"]) for k, w in (("quiet", 0.6), ("all", 0.4))
    )


def fit_recipe(scores, y, a, quiet, key):
    shared, local = ROUTES[key]
    names = local or shared
    beta, correction = candidate(matrix(scores, shared), y, a)
    if len(names) > len(shared):
        beta = np.insert(beta, -1, np.zeros(len(names) - len(shared)))
    recipe = {
        "choice": key,
        "names": list(names),
        "blend": beta.tolist(),
        "correction": correction.tolist(),
        "shift": 0.0,
    }
    if local:
        params, adjustment = candidate(matrix(scores, names)[quiet], y[quiet], a[quiet])
        recipe["local"] = {"blend": params.tolist(), "correction": adjustment.tolist()}
    return recipe


def apply_route(logits, a, quiet, recipe):
    def predict(part):
        return margin(logits, a, np.asarray(part["blend"]), part["correction"])

    z = predict(recipe)
    if "local" in recipe:
        z = np.where(quiet, 0.5 * (z + predict(recipe["local"])), z)
    return z + recipe["shift"]


def assess(scores, y, groups, a, quiet):
    oof = estimate(scores, y, groups, a, quiet)
    table = {name: sides(y, z, quiet) for name, z in oof.items()}
    reference = table["v3"]["all"]
    eligible = [
        name
        for name, row in table.items()
        if row["all"]["auroc"] >= reference["auroc"] - 0.001
        and row["all"]["brier"] <= reference["brier"] + 0.001
    ]
    best = max(eligible, key=lambda k: ranking(table[k]))
    recipe = fit_recipe(scores, y, a, quiet, best)
    return recipe, table, oof


def offsets(y, z, quiet, reference):
    """A common shift changes recall without reversing any risk ordering."""
    grid = {k / 20: sides(y, z + k / 20, quiet) for k in range(13)}

    def eligible(row, tolerance):
        return (
            row["all"]["normalized_mcc"] >= reference["all"]["normalized_mcc"] - tolerance
            and row["all"]["brier"] <= reference["all"]["brier"] + tolerance / 2
            and row["quiet"]["normalized_mcc"] >= reference["quiet"]["normalized_mcc"] - 0.005
        )

    def utility(r):
        return sum(r[k]["f1"] + r[k]["normalized_mcc"] for k in ("quiet", "all"))

    balanced = max(
        (k for k, r in grid.items() if eligible(r, 0.004)),
        key=lambda k: utility(grid[k]),
        default=0.0,
    )
    recall = max(
        (k for k, r in grid.items() if eligible(r, 0.02)),
        key=lambda k: grid[k]["quiet"]["f1"],
        default=balanced,
    )
    shifts = {"neutral": 0.0, "balanced": balanced, "recall": recall}
    return shifts, {k: grid[v] for k, v in shifts.items()}
