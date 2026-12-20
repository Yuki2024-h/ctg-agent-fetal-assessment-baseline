"""Select an ordering on calibration groups, freeze it, then evaluate the holdout."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import torch
from scipy.special import expit

from .diagnostics import limits
from .evaluation import metrics
from .quiet_data import LEVEL
from .rank_policy import columns, pairwise, predict, select
from .rank_scores import (
    MAIN,
    NEW,
    OLD,
    OUT,
    SHIFTED,
    collect,
    dev_hashes,
    experts,
    load_new,
)
from .refine import HERE, RESULTS, read, weights, write
from .research import UPGRADE, Data
from .train import save_checkpoint
from .upgrade import KEYS, compare
from .verify_quiet import true_at_budget


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(base, states, recipe, points):
    names = recipe["names"]
    n = len(base["branches"])
    if list(base["branches"]) != names[:n]:
        raise ValueError("Incompatible base predictor")
    additional = {}
    for name in names[n:]:
        state = states[name]
        if recipe["average"] and name in SHIFTED:
            state = {**state, "radius": 2}
        additional[name] = state
    ext = {**base["extension"], "experts": additional}
    return {
        **base,
        "format": 3,
        "extension": ext,
        "branches": names,
        "blend": recipe["blend"],
        "correction": recipe["correction"],
        "phase_blend": recipe.get("phase_blend"),
        "operating_points": points,
        "shift": points["balanced"],
    }


def make_model(full, new, recipe, points):
    base = weights(
        HERE.parent / "checkpoints/task3_hybrid.pt" if full else RESULTS / "hybrid_eval.pt"
    )
    old, previous = experts(full)
    return pack(base, {**old, **previous, **new}, recipe, points)


def single(y, scores, q):
    keys = [*NEW, *(k + "_avg" for k in SHIFTED), *OLD[-2:]]
    return {
        name: {
            part: metrics(y[i], expit(scores[name][i]))["auroc"]
            for part, i in (("all", np.ones(len(y), bool)), ("quiet", q))
        }
        for name in keys
    }


def calibration(d):
    with np.load(OUT / "cal.npz") as cache:
        if str(cache["digest"]) != d.digest or not np.array_equal(cache["indices"], d.ca):
            raise ValueError("Mismatched calibration rows")
        if not np.array_equal(cache["checkpoints"], list(dev_hashes().values())):
            raise ValueError("Rebuild calibration scores after changing a development model")
        return dict(cache)


def freeze(d):
    idx = d.ca
    v4 = read(RESULTS / "quiet.json")
    points = v4["operating_points"]
    low = d.x[idx, LEVEL] <= v4["cutoff"]
    scores = calibration(d)
    choice, cv, recipe = select(scores, d.y[idx], d.phase[idx], d.groups[idx], low)
    np.testing.assert_allclose(
        cv["focus"]["all"]["auroc"], v4["calibration_cv"]["controls"]["all"]["auroc"], atol=1e-7
    )
    dev = load_new(d, False)
    model = make_model(False, dev, recipe, points)
    report = {
        "choice": choice,
        "operating_points": points,
        "cutoff": v4["cutoff"],
        "selection": "Group-disjoint 5-fold calibration. Require AUROC >= V4. Utility is 75% overall AUROC, 20% quiet AUROC, 2.5% precision in top half overall and 2.5% precision in top fifth of quiet windows.",
        "release_rule": "Promote only if held-out overall AUROC increases vs focus and quiet AUROC loses at most 0.001. Otherwise keep focus.",
        "cv": cv,
        "recipe": recipe,
        "calibration_single_auroc": single(d.y[idx], scores, low),
        "models": {"eval": save_checkpoint(OUT / "rank_eval.pt", model)},
        "dev_hashes": dev_hashes(),
    }
    write(OUT / "frozen.json", report)
    print(choice, cv[choice], flush=True)


def refit(d):
    report = read(OUT / "frozen.json")
    full = load_new(d, True)
    deploy = make_model(True, full, report["recipe"], report["operating_points"])
    info = {
        "full": save_checkpoint(OUT / "task3_rank.pt", deploy),
        "study": save_checkpoint(OUT / "rank_study.pt", {"dev": load_new(d, False), "full": full}),
    }
    write(OUT / "full.json", info)
    print(info, flush=True)


def ablations(d, scores, report):
    """Post-selection diagnostics only. Refit the stack on calibration rows for each omission."""
    chosen = report["recipe"]
    if chosen["rule"] != "phase":
        return {}
    ca, ix = d.ca, d.test
    cal = calibration(d)
    q = d.x[ix, LEVEL] <= report["cutoff"]
    variants = {f"without_{k}": {k, k + "_control"} for k in MAIN}
    variants.update(
        without_averaging=set(), without_phase_weights=set(), without_new_models=set(NEW)
    )
    results = {}
    for key, removed in variants.items():
        recipe = {
            "names": [k for k in chosen["names"] if k not in removed],
            "average": key != "without_averaging",
            "correction": [0.0, 0.0],
        }
        beta, delta = pairwise(
            columns(cal, recipe), d.y[ca], d.phase[ca], key != "without_phase_weights"
        )
        recipe.update(blend=beta, phase_blend=delta)
        z = predict(columns(scores, recipe), d.phase[ix], recipe)
        results[key] = {}
        for label, mask in (("all", np.ones(len(q), bool)), ("quiet", q)):
            y = d.y[ix][mask]
            n = report["budgets"][label]["k"]
            auc = metrics(y, expit(z[mask]))["auroc"]
            results[key][label] = {
                "auroc": auc,
                "true_positives_at_k": true_at_budget(y, z[mask], n),
                "full_minus_ablated_auroc": report["holdout"]["balanced"][label]["auroc"] - auc,
            }
    return results


def evaluate(d):
    report = read(OUT / "frozen.json")
    if digest(OUT / "rank_eval.pt") != report["models"]["eval"] or any(
        digest(OUT / f"dev_{k}.pt") != report["dev_hashes"][k] for k in NEW
    ):
        raise ValueError("Changed development checkpoint after selection")
    ix = d.test
    y, g, a = d.y[ix], d.groups[ix], d.phase[ix]
    q = d.x[ix, LEVEL] <= report["cutoff"]
    scores = collect(d, ix, load_new(d, False))
    recipe = report["recipe"]
    z = predict(columns(scores, recipe), a, recipe)
    focus = weights(RESULTS / "focus_eval.pt")
    old = predict(np.column_stack([scores[k] for k in focus["branches"]]), a, focus)
    points = report["operating_points"]
    values = {
        "public": np.load(UPGRADE / "public.npy")[ix],
        "focus": expit(old + focus["shift"]),
        "focus_neutral": expit(old),
        **{k: expit(z + v) for k, v in points.items()},
    }
    np.save(OUT / "balanced.npy", values["balanced"])
    masks = {"all": np.ones(len(y), bool), "quiet": q, "active": ~q, "early": a < 0, "late": a > 0}
    report["n"] = {
        k: {"windows": int(m.sum()), "positive": int(y[m].sum()), "groups": len(np.unique(g[m]))}
        for k, m in masks.items()
    }
    report["holdout"] = {
        name: {k: metrics(y[m], v[m]) for k, m in masks.items()} for name, v in values.items()
    }
    table = report["holdout"]
    v4 = read(RESULTS / "quiet.json")
    for name, reference in (("public", "public"), ("focus", "balanced")):
        for key in ("all", "quiet", "active"):
            for metric in (*KEYS, "fp", "fn"):
                if abs(table[name][key][metric] - v4["holdout"][reference][key][metric]) > 1e-6:
                    raise ValueError("Reference result does not reproduce")
    report["holdout_single_auroc"] = single(y, scores, q)
    report["target"] = v4["target"]
    report["limits"] = {k: limits(y[m], values["balanced"][m]) for k, m in masks.items()}
    report["budgets"] = {}
    for key, m in masks.items():
        k = int((values["focus"][m] >= 0.5).sum())
        report["budgets"][key] = {
            "k": k,
            "true_positives": {
                name: true_at_budget(y[m], values[name][m], k)
                for name in ("public", "focus", "balanced")
            },
        }
    report["promote"] = bool(
        table["balanced"]["all"]["auroc"] > table["focus"]["all"]["auroc"]
        and table["balanced"]["quiet"]["auroc"] >= table["focus"]["quiet"]["auroc"] - 0.001
    )
    print(table["balanced"], report["budgets"], report["promote"], flush=True)
    report["post_selection_ablations"] = ablations(d, scores, report)
    report["bootstrap"] = {
        name: {
            key: compare(y[m], values[name][m], values["balanced"][m], g[m])
            for key, m in (("all", masks["all"]), ("quiet", q))
        }
        for name in ("public", "focus")
    }
    write(OUT / "evaluation.json", report)


def publish_report():
    report = read(OUT / "evaluation.json")
    report["models"].update(read(OUT / "full.json"))
    for k, name in (
        ("eval", "rank_eval.pt"),
        ("study", "rank_study.pt"),
        ("full", "task3_rank.pt"),
    ):
        if report["models"][k] != digest(OUT / name):
            raise ValueError("Mismatched artifact")
    for k in ("label_process_profile", "label_process_context", "outside_diagnostic"):
        report[k] = read(OUT / f"{k}.json")
    write(OUT / "rank.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "refit", "evaluate", "report"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "report":
        publish_report()
    else:
        {"freeze": freeze, "refit": refit, "evaluate": evaluate}[args.stage](Data())
