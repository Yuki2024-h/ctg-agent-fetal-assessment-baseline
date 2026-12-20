"""Phase-aware empirical AUC optimization over every positive-negative pair."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .rank_policy import columns, ordering, pairwise, predict
from .rank_scores import NEW, OLD


def band_moments(query, reference):
    """Sum clipped cubic losses and derivatives with sorted prefix moments."""
    ordered = np.sort(reference)
    lo, hi = np.searchsorted(ordered, [query - 1, query + 1])
    count = hi - lo

    def moment(order):
        prefix = np.r_[0.0, np.cumsum(ordered**order)]
        return prefix[hi] - prefix[lo]

    one, two, three = moment(1), moment(2), moment(3)
    first = count * query - one
    second = query * (first - one) + two
    third = query * (second - query * one + 2 * two) - three
    loss = len(ordered) - hi + 0.5 * count - 0.75 * first + 0.25 * third
    slope = 0.75 * (second - count)
    return loss, slope


def smooth_auc(z, y, width):
    """One minus smooth concordance. Exact O(n log n) loss, O(n) storage."""
    if width <= 0 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Need positive width and both binary classes")
    pos, neg = y == 1, y == 0
    p, n = z[pos] / width, z[neg] / width
    loss, dp = band_moments(p, n)
    _, dn = band_moments(-n, -p)
    grad = np.empty(len(z), float)
    grad[pos], grad[neg] = dp, -dn
    pairs = len(p) * len(n)
    return loss.sum() / pairs, grad / (width * pairs)


def sharpen(x, y, a, quiet, initial, mode):
    """Concentrate gradient on small logit gaps while retaining a pointwise anchor."""
    h = np.column_stack([x, np.ones(len(x))])
    design = np.column_stack([h, h * a[:, None]])
    d = x.shape[1]
    penalty = np.r_[np.full(d, 0.006), 0.0, np.full(d, 0.065), 0.03]
    beta = initial.copy()
    blocks = [(np.ones(len(y), bool), 1.0)]
    if mode == "strata":
        blocks = [(blocks[0][0], 0.54), (quiet, 0.25), (a < 0, 0.21)]
    for width in (1.2, 0.45):

        def objective(b, tau=width):
            z = design @ b
            value = 0.25 * np.mean(np.logaddexp(0, z) - z * y)
            grad = 0.25 * (expit(z) - y) / len(y)
            for mask, weight in blocks:
                risk, gradient = smooth_auc(z[mask], y[mask], tau)
                value += 0.75 * weight * risk
                grad[mask] += 0.75 * weight * gradient
            delta = b - initial
            return value + penalty @ (delta**2), design.T @ grad + 2 * penalty * delta

        fit = minimize(
            objective,
            beta,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 3.0)] * d + [(-3.0, 3.0)] * (d + 2),
            options={"maxiter": 300, "ftol": 1e-10},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        beta = fit.x
    return beta[: d + 1], beta[d + 1 :]


def routes(names):
    base = OLD + NEW
    hard = tuple(
        k
        for k in names
        if k
        in (
            "hard",
            "hard_global",
            "residual_rank",
            "physiology",
            "activation_rank",
            "activation_all",
        )
    )
    proposals = tuple(k for k in names if not k.endswith("_control"))
    controls = tuple(k for k in names if k.endswith("_control"))
    for view, average in (("plain", False), ("shift", True)):
        for tag, extra in (
            ("previous", ()),
            ("hard", hard),
            ("deep", ("activation_rank_control", "cross_rank")),
            (
                "diverse",
                (
                    "activation_rank_control",
                    "cross_rank",
                    "physiology",
                    "residual_rank",
                ),
            ),
            ("proposed", proposals),
            ("controls", controls),
            ("all", names),
        ):
            for method in (
                ("pair",)
                if tag in ("controls", "previous")
                else ("pair", "smooth", "strata")
            ):
                yield (
                    f"{view}_{tag}_{method}",
                    {
                        "names": list(base + extra),
                        "average": average,
                        "rule": method,
                        "correction": [0.0, 0.0],
                    },
                )


def fit(x, y, a, low, recipe, cache):
    key = (recipe["average"], tuple(recipe["names"]))
    if key not in cache:
        shared, shift = pairwise(x, y, a, True)
        cache[key] = np.r_[shared, shift]
    beta = cache[key]
    if recipe["rule"] == "pair":
        w, v = np.split(beta, 2)
    else:
        w, v = sharpen(x, y, a, low, beta, recipe["rule"])
    return {**recipe, "blend": w.tolist(), "phase_blend": v.tolist()}


def select(scores, names, y, a, groups, low):
    candidates = dict(routes(names))
    oof = {name: np.empty(len(y)) for name in candidates}
    for i, fold in enumerate(
        np.array_split(np.random.default_rng(5).permutation(np.unique(groups)), 5)
    ):
        valid = np.isin(groups, fold)
        keep = ~valid
        cache = {}
        for name, recipe in candidates.items():
            x = columns(scores, recipe)
            frozen = fit(x[keep], y[keep], a[keep], low[keep], recipe, cache)
            oof[name][valid] = predict(x[valid], a[valid], frozen)
        print("Calibration fold", i + 1, flush=True)
    cv = {name: ordering(y, z, low) for name, z in oof.items()}
    active = [name for name in cv if not ("previous" in name or "controls" in name)]
    # Select on ordering only. Diagnostic top-k metrics never enter the choice.
    choice = max(
        active,
        key=lambda k: 0.85 * cv[k]["all"]["auroc"] + 0.15 * cv[k]["quiet"]["auroc"],
    )
    recipe = candidates[choice]
    winner = fit(columns(scores, recipe), y, a, low, recipe, {})
    return choice, cv, winner
