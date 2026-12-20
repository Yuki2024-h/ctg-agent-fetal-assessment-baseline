"""Freeze low-variability experiments on calibration groups, then evaluate separately."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import torch
from scipy.special import expit

from .diagnostics import limits
from .evaluation import metrics
from .quiet_data import LEVEL, OUT, cutoff
from .quiet_policy import apply_route, assess, fit_recipe, offsets, sides
from .quiet_scores import collect, load
from .refine import HERE, RESULTS, matrix, read, weights, write
from .research import UPGRADE, Data
from .train import save_checkpoint
from .upgrade import KEYS, compare


def pack(state, experts, recipe, points, cut):
    """Retain only new networks that contribute a nonzero coefficient."""
    n = len(state["branches"])
    if list(state["branches"]) != recipe["names"][:n]:
        raise ValueError("Mismatched base branches")
    keep = [
        i
        for i in range(len(recipe["names"]))
        if i < n
        or recipe["blend"][i] != 0
        or ("local" in recipe and recipe["local"]["blend"][i] != 0)
    ]
    names = [recipe["names"][i] for i in keep]
    ext = {**state["extension"], "experts": {name: experts[name] for name in names[n:]}}

    def coefficients(part):
        return {"blend": [part["blend"][i] for i in keep + [-1]], "correction": part["correction"]}

    result = {
        **state,
        "format": 3,
        "branches": names,
        "extension": ext,
        **coefficients(recipe),
        "cutoff": cut,
        "operating_points": points,
        "shift": points["balanced"],
    }
    if "local" in recipe:
        result["local"] = coefficients(recipe["local"])
    return result


def select(d):
    idx = d.ca
    cut = cutoff(d)
    y, g, a, q = d.y[idx], d.groups[idx], d.phase[idx], d.x[idx, LEVEL] <= cut
    with np.load(OUT / "cal.npz") as cache:
        if not np.array_equal(cache["indices"], idx) or not np.array_equal(cache["quiet"], q):
            raise ValueError("Unexpected calibration rows")
        scores = {k: cache[k] for k in cache.files if k not in ("indices", "quiet")}
    recipe, table, oof = assess(scores, y, g, a, q)
    points, policy = offsets(y, oof[recipe["choice"]], q, table["v3"])
    dev = load(d, False)
    report = {
        "choice": recipe["choice"],
        "cutoff": cut,
        "rule": "60% quiet, 40% overall AUROC minus Brier on five group-disjoint calibration folds; keep overall AUROC and Brier within 0.001 of v3 or better.",
        "operating_points": points,
        "calibration_policy": policy,
        "calibration_cv": table,
        "models": {},
        "train_companion_rates": dev["specialist"]["rates"],
        "single_calibration": {
            k: sides(y, scores[k], q)
            if k not in ("specialist", "simple")
            else {"quiet": metrics(y[q], expit(scores[k][q]))}
            for k in dev
        },
        "recipes": {
            name: fit_recipe(scores, y, a, q, name)
            for name in dict.fromkeys([recipe["choice"], "joint", "paired_specialist"])
        },
    }
    original = weights(RESULTS / "ablation.pt")
    for label, new, base, path in (
        ("eval", dev, RESULTS / "hybrid_eval.pt", "focus_eval.pt"),
        ("full", load(d, True), HERE.parent / "checkpoints/task3_hybrid.pt", "task3_focus.pt"),
    ):
        old = original["dev" if label == "eval" else "full"]
        state = pack(weights(base), {**old, **new}, recipe, points, cut)
        report["models"][label] = save_checkpoint(OUT / path, state)
        print(label, state["branches"], state["blend"], flush=True)
    report["models"]["study"] = save_checkpoint(
        OUT / "quiet_study.pt", {"eval": dev, "full": load(d, True)}
    )
    write(OUT / "frozen.json", report)
    print(recipe["choice"], points, policy, flush=True)


def evaluate(d):
    report = read(OUT / "frozen.json")
    for name, filename in (
        ("eval", "focus_eval.pt"),
        ("full", "task3_focus.pt"),
        ("study", "quiet_study.pt"),
    ):
        if hashlib.sha256((OUT / filename).read_bytes()).hexdigest() != report["models"][name]:
            raise ValueError("Changed model since calibration")
    ix = d.test
    y, g, a = d.y[ix], d.groups[ix], d.phase[ix]
    q = d.x[ix, LEVEL] <= report["cutoff"]
    scores = collect(d, ix)
    state = weights(OUT / "focus_eval.pt")
    z = apply_route(matrix(scores, state["branches"]), a, q, {**state, "shift": 0.0})

    def predict(recipe):
        return apply_route(matrix(scores, recipe["names"]), a, q, recipe)

    np.testing.assert_allclose(z, predict(report["recipes"][report["choice"]]), atol=1e-8)
    v3 = weights(RESULTS / "combined_eval.pt")
    old = apply_route(matrix(scores, v3["branches"]), a, q, v3)
    public = np.load(UPGRADE / "public.npy")[ix]
    control = read(RESULTS / "replay.json")
    for name, p in (("public", public), ("combined", expit(old))):
        result = metrics(y, p)
        if any(abs(result[k] - control["metrics"][name][k]) > 1e-6 for k in KEYS):
            raise ValueError("Baseline does not reproduce")
    table = {"v3": sides(y, old, q), "public": sides(y, scores["public_native"], q)}
    for key, shift in report["operating_points"].items():
        table[key] = sides(y, z + shift, q)
        np.save(OUT / f"{key}.npy", expit(z + shift))
    report["holdout"] = table
    report["n"] = {
        "total": len(ix),
        "groups": len(np.unique(g)),
        "quiet": int(q.sum()),
        "quiet_positive": int(y[q].sum()),
    }
    report["single_holdout"] = {
        k: sides(y, scores[k], q)
        if k not in ("simple", "specialist")
        else {"quiet": metrics(y[q], expit(scores[k][q]))}
        for k in report["single_calibration"]
    }
    report["unshifted_comparisons"] = {
        k: sides(y, predict(r), q) for k, r in report["recipes"].items()
    }
    report["target"] = {k: 1.15 * table["public"]["all"][k] for k in KEYS}
    report["limits"] = {"all": limits(y, expit(z)), "quiet": limits(y[q], expit(z[q]))}
    print(table, flush=True)
    report["bootstrap"] = {}
    p = expit(z + report["operating_points"]["balanced"])
    for key, baseline in (("public", public), ("v3", expit(old))):
        report["bootstrap"][key] = {
            "all": compare(y, baseline, p, g),
            "quiet": compare(y[q], baseline[q], p[q], g[q]),
        }
    write(OUT / "quiet.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    (evaluate if args.evaluate else select)(Data())
