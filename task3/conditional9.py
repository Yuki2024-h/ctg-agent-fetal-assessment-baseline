"""Predict a missing window's risk distribution, then integrate out its ordinal bins.

Only the fit partition supplies pairs. A prediction never consults a second
record. This is an offline research experiment, not a competition runner.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit

from .context8 import auc, fit
from .deep_maps import cache
from .deep_readout import describe
from .fusion import risk_logit
from .kernel8 import kernel
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .rank_experiment import digest
from .refine import RESULTS, weights, write
from .research import UPGRADE, Data

OUT = Path("runs/task3/v9")
BASE = RESULTS / "tangent_eval.pt"


def basis(d):
    """Reuse the fit-only synthetic landmark map. No full-data heads."""
    path = OUT / "conditional_basis.npz"
    if path.exists():
        with np.load(path) as data:
            if str(data["source"]) != digest(BASE) or str(data["waves"]) != d.digest:
                raise ValueError("Changed basis")
            return data["z"]
    model = weights(BASE)["tangent"]
    v, mu, sd = (model[k].numpy().astype(np.float32) for k in ("v", "mu", "sd"))
    e, b = np.linalg.eigh(kernel(v, v, "ntk").astype(float))
    proj = (b / np.sqrt(e.clip(0.003))).astype(np.float32)
    maps = cache(d)
    z = np.empty((len(d.y), len(v)), np.float32)
    for j in np.array_split(np.arange(len(d.y)), 330):
        h = transform(describe(maps[j], d.x[j], "joint"), mu, sd)
        z[j] = kernel(h, v, "ntk") @ proj
    np.savez(path, z=z, source=digest(BASE), waves=d.digest)
    return z


def design(z, a, u, scale):
    return np.column_stack(
        [z, scale * a[:, None] * z, 0.23 * u, 0.23 * a * u, 0.18 * a]
    ).astype(np.float32)


def targets(t, a, bins):
    """Within each input phase give equal mass to each teacher interval."""
    b = np.empty(len(t), dtype=int)
    for sign in (-1, 1):
        mask = a == sign
        cut = np.quantile(t[mask], np.arange(1, bins) / bins)
        b[mask] = np.searchsorted(cut, t[mask])
    return b


def probabilities(cdf):
    # Monotone rearrangement of ordinal CDF estimates.
    p = np.sort(cdf.clip(0.0, 1.0), axis=1)
    return np.diff(p, axis=1, prepend=0.0, append=1.0)


def marginal(base, impact, mass):
    """Numerically stable marginalization of a logistic missing-view model."""
    risk = (expit(base[:, None] + impact) * mass).sum(1)
    return logit(risk.clip(1e-7, 1.0 - 1e-7))


def train(x, y, a, missing, design_a, penalty):
    """Predict bin probabilities by joint ridge, then condition outcome on bins."""
    h = x[: len(y)]
    test = x[len(y) :]
    raw = fit(h, y, penalty)
    direct = test @ raw[:-1] + raw[-1]
    yield "direct", direct
    h1 = np.column_stack([h, np.ones_like(a)])
    v1 = np.column_stack([test, np.ones_like(design_a)])
    gram = (h1.T @ h1).astype(float)
    factors = {
        k: cho_factor(gram + k * np.eye(len(gram)), check_finite=False)
        for k in (1.5, 12.0)
    }
    for bins in (5, 13):
        cats = targets(missing, a, bins)
        cdf = (cats[:, None] <= np.arange(bins - 1)).astype(np.float32)
        hits = np.eye(bins, dtype=np.float32)[cats]
        evidence = np.column_stack([hits, hits * a[:, None]]) * 0.09
        coef = fit(np.column_stack([h, evidence]), y, penalty)
        base = test @ coef[: h.shape[1]] + coef[-1]
        common, interaction = np.split(coef[h.shape[1] : -1], 2)
        impact = 0.09 * (common + design_a[:, None] * interaction)
        rhs = h1.T @ cdf
        for reg, factor in factors.items():
            pred = v1 @ cho_solve(factor, rhs, check_finite=False)
            mass = probabilities(pred)
            z = marginal(base, impact, mass)
            key = f"ordinal_{bins}_{reg}"
            yield key, z
            # Restrict the correction to the early phase, where more is missing.
            yield key + "_early", np.where(design_a < 0, z, direct)


def evaluate(d, i, z):
    masks = {
        "all": np.ones(len(i), bool),
        "early": d.phase[i] < 0,
        "late": d.phase[i] > 0,
        "quiet": d.x[i, LEVEL] <= cutoff(d),
    }
    return {k: auc(d.y[i][m], z[m]) for k, m in masks.items()}


def normal_transfer(x, y, a, missing, eval_a, penalty):
    """Propagate uncertainty about the unseen risk through a conditional outcome model."""
    n = len(y)
    # Saturating the public logits stabilizes the second-moment regression.
    t = 3.0 * np.tanh(missing / 3.0)
    phi = np.column_stack([t, t * t - 2.0, np.tanh(2.0 * t)]).astype(np.float32)
    h = x[:n]
    test = x[n:]
    first = np.column_stack([h, np.ones_like(a)])
    second = np.column_stack([test, np.ones_like(eval_a)])
    gram = (first.T @ first).astype(float)
    labels = np.column_stack([t, t * t])
    rhs = first.T @ labels
    direct = fit(h, y, penalty)
    control = test @ direct[:-1] + direct[-1]
    nodes, w = np.polynomial.hermite.hermgauss(19)
    w = w / np.sqrt(np.pi)
    models = []
    for size in (1, 3):
        obs = phi[:, :size]
        full = np.column_stack([h, 0.09 * obs, 0.09 * obs * a[:, None]])
        b = fit(full, y, penalty)
        main = test @ b[: h.shape[1]] + b[-1]
        coef, interaction = np.split(b[h.shape[1] : -1], 2)
        models.append((size, main, 0.09 * (coef + eval_a[:, None] * interaction)))
    for reg in (0.12, 0.50, 2.0, 8.0):
        factor = cho_factor(gram + reg * np.eye(len(gram)), check_finite=False)
        moments = second @ cho_solve(factor, rhs, check_finite=False)
        mu = moments[:, 0].clip(-3, 3)
        sigma = np.sqrt((moments[:, 1] - mu**2).clip(0.1, 6.0))
        approx = (mu[:, None] + sigma[:, None] * np.sqrt(2.0) * nodes).clip(-3.0, 3.0)
        terms = np.stack([approx, approx**2 - 2.0, np.tanh(2.0 * approx)], axis=-1)
        for size, main, coef in models:
            impact = np.einsum("ijk,ik->ij", terms[:, :, :size], coef)
            mean = expit(main[:, None] + impact) @ w
            pred = logit(mean.clip(1e-7, 1.0 - 1e-7))
            key = f"gaussian_{size}_{reg}"
            yield key, pred
            confidence = 1.0 / (1.0 + sigma**2)
            yield key + "_adaptive", control + confidence * (pred - control)
            yield key + "_front", np.where(eval_a < 0, pred, control)


def cross_view(z, a, n, reg):
    """Map one view into the conditional mean of the paired kernel coordinates.

    The two directions have separate fit-only linear operators. A group is only
    needed to estimate the operators. The model applies them row by row.
    """
    sibling = np.arange(n).reshape(-1, 2)[:, ::-1].ravel()
    if not np.all(a[sibling] == -a[:n]):
        raise ValueError("Unmatched training phases")
    out = np.zeros_like(z)
    for sign in (-1, 1):
        idx = np.flatnonzero(a[:n] == sign)
        source = z[idx]
        target = z[sibling[idx]]
        x0, y0 = source.mean(0), target.mean(0)
        source -= x0
        target -= y0
        gram = source.T @ source
        gram.flat[:: len(gram) + 1] += reg
        op = cho_solve(cho_factor(gram), source.T @ target)
        row = np.flatnonzero(a == sign)
        out[row] = (z[row] - x0) @ op + y0
    return out


def projected_scores(z, a, u, n, y):
    x = design(z, a, u, 0.35)
    direct = fit(x[:n], y, 0.000015)
    base = x[n:] @ direct[:-1] + direct[-1]
    for reg in (0.2, 3.0, 35.0):
        projected = cross_view(z, a, n, reg)
        for mode in ("residual", "shared", "concatenate"):
            if mode == "residual":
                design_x = design(z - 0.3 * projected, a, u, 0.35)
            elif mode == "shared":
                design_x = design(z + 0.4 * projected, a, u, 0.35)
            else:
                design_x = np.column_stack([x, 0.6 * projected])
            b = fit(design_x[:n], y, 0.000015)
            pred = design_x[n:] @ b[:-1] + b[-1]
            yield f"{mode}_{reg}", pred
            yield f"{mode}_{reg}_front", np.where(a[n:] < 0, pred, base)
            del design_x


def candidates(z, a, u, n, y, missing, mode):
    if mode == "projection":
        yield from projected_scores(z, a, u, n, y)
        return
    method = normal_transfer if mode == "normal" else train
    configs = (
        ((0.35, 0.000015), (0.25, 0.000008), (0.45, 0.000025))
        if mode == "normal"
        else ((0.35, 0.000015), (0.60, 0.000035), (0.25, 0.000008))
    )
    for scale, penalty in configs:
        x = design(z, a, u, scale)
        for name, score in method(x, y, a[:n], missing, a[n:], penalty):
            yield f"{name}_{scale}_{penalty}", score
        del x


def run(d, mode):
    OUT.mkdir(exist_ok=True, parents=True)
    tr = ordered_pairs(d, d.tr)
    ix = np.r_[tr.ravel(), d.ca, d.test]
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    missing = public[tr[:, ::-1]].ravel()
    z = basis(d)[ix]
    del d.waves, d.tokens
    n, c = len(d.tr), len(d.ca)
    values = {}
    report = {}
    for k, pred in candidates(
        z, d.phase[ix], public[ix], n, d.y[ix[:n]], missing, mode
    ):
        report[k] = evaluate(d, d.ca, pred[:c])
        values[k] = pred
        print(k, report[k]["all"], report[k]["early"], flush=True)
    eligible = [k for k in report if not k.startswith("direct")]
    choices = {
        key: max(eligible, key=lambda k: report[k][metric])
        for key, metric in (("student", "all"), ("front", "early"))
    }
    if mode == "ordinal":
        choices["control"] = max(
            (k for k in report if k.startswith("direct")),
            key=lambda k: report[k]["all"],
        )
    scopes = {
        "normal": "Conditional Gaussian and 19-point quadrature on fit-only target. Calibration-selected configurations on reused split.",
        "ordinal": "Fit-group complementary public risk quantiles. Only one independent 20-minute input at inference. Calibration-selected configurations on reused split.",
        "projection": "Projected cross-view conditional mean in synthetic kernel coordinates. Calibration-selected configurations on reused split.",
    }
    result = {
        "scope": scopes[mode],
        "choice": choices,
        "calibration": report,
        "holdout": {},
    }
    path = OUT / ("conditional" if mode == "ordinal" else "conditional_" + mode)
    write(path.with_suffix(".json"), result)
    out = {}
    for name, k in choices.items():
        scores = values[k]
        result["holdout"][name] = evaluate(d, d.test, scores[c:])
        out[f"{name}_cal"] = scores[:c]
        out[f"{name}_test"] = scores[c:]
    print(result["holdout"], flush=True)
    np.savez(
        path.with_suffix(".npz"),
        **out,
        cal_indices=d.ca,
        test_indices=d.test,
        digest=d.digest,
    )
    write(path.with_suffix(".json"), result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--normal", action="store_true")
    group.add_argument("--projected", action="store_true")
    args = parser.parse_args()
    run(
        Data(),
        "normal" if args.normal else "projection" if args.projected else "ordinal",
    )
