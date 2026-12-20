"""Fit, freeze and audit the V7 single-window ensemble."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .deep_ensemble import NEW
from .deep_maps import OUT, signatures
from .deep_policy import select
from .deep_scores import get, hashes, models
from .evaluation import metrics
from .predict import predict_manifest
from .quiet_data import LEVEL
from .rank_experiment import digest
from .rank_policy import columns, predict
from .refine import RESULTS, read, weights, write
from .research import CACHE, UPGRADE, Data
from .train import save_checkpoint
from .upgrade import compare
from .verify_quiet import true_at_budget
from .verify_rank import average_precision
from .verify_refinement import probabilities, validate


def single(y, scores, q, a):
    return {
        k: {
            part: metrics(y[m], expit(scores[k][m]))["auroc"]
            for part, m in (
                ("all", np.ones(len(y), bool)),
                ("quiet", q),
                ("early", a < 0),
                ("late", a > 0),
            )
        }
        for k in NEW
    }


def package(full, states, recipe):
    path = (
        RESULTS.parent.parent / "checkpoints/task3_chase.pt"
        if full
        else RESULTS / "chase_eval.pt"
    )
    expected = read(RESULTS / "chase.json")["models"]["full" if full else "eval"]
    if digest(path) != expected:
        raise ValueError("V6 base weights changed")
    base = weights(path)
    n = len(base["branches"])
    if recipe["names"][:n] != base["branches"] or not recipe["average"]:
        raise ValueError("Incompatible V6 branch order")
    base["extension"]["deep"] = {k: states[k] for k in recipe["names"][n:]}
    base.update(
        branches=recipe["names"],
        blend=recipe["blend"],
        phase_blend=recipe["phase_blend"],
        correction=recipe["correction"],
    )
    return base


def freeze(d):
    prior = read(RESULTS / "pool.json")
    old = read(RESULTS / "chase.json")
    i = d.ca
    q = d.x[i, LEVEL] <= old["cutoff"]
    scores = get(d, "cal")
    choice, cv, recipe = select(
        scores, prior["recipe"]["names"], d.y[i], d.phase[i], d.groups[i], q
    )
    control = prior["means_and_scales"]["stacked"]
    for part in ("all", "quiet"):
        np.testing.assert_allclose(
            cv["v6_pair"][part]["auroc"], control[part]["auroc"], atol=1e-6
        )
    report = {
        "choice": choice,
        "cv": cv,
        "recipe": recipe,
        "selection": "Maximize overall out-of-fold AUROC in five calibration folds split by overlap group. V6 and matched controls are references.",
        "promotion": "Require overall AUROC to exceed V6 pooled by at least 0.0005 and quiet AUROC not to fall vs V6 default. No new thresholds.",
        "operating_points": old["operating_points"],
        "cutoff": old["cutoff"],
        "development_heads": hashes(),
        "upstream": signatures(),
        "calibration_single": single(d.y[i], scores, q, d.phase[i]),
        "source": read(OUT / "domain7.json"),
        "models": {
            "eval": save_checkpoint(
                OUT / "deep_eval.pt", package(False, models(d, False), recipe)
            )
        },
    }
    write(OUT / "frozen.json", report)
    print(choice, cv[choice], flush=True)


def refit(d):
    r = read(OUT / "frozen.json")
    full = models(d, True)
    dev = models(d, False)
    info = {
        "full": save_checkpoint(
            OUT / "task3_deep.pt", package(True, full, r["recipe"])
        ),
        "study": save_checkpoint(OUT / "deep_study.pt", {"dev": dev, "full": full}),
    }
    write(OUT / "full.json", info)


def evaluate(d):
    r = read(OUT / "frozen.json")
    if r["development_heads"] != hashes() or r["models"]["eval"] != digest(
        OUT / "deep_eval.pt"
    ):
        raise ValueError("Changed model after freezing")
    idx = d.test
    y = d.y[idx]
    a = d.phase[idx]
    g = d.groups[idx]
    q = d.x[idx, LEVEL] <= r["cutoff"]
    scores = get(d, "test")
    old = read(RESULTS / "chase.json")
    pool = read(RESULTS / "pool.json")

    def margin(recipe):
        return predict(columns(scores, recipe), a, recipe)

    z = margin(r["recipe"])
    values = {
        "public": np.load(UPGRADE / "public.npy")[idx],
        "chase": expit(margin(old["recipe"]) + r["operating_points"]["balanced"]),
        "pooled": expit(margin(pool["recipe"]) + r["operating_points"]["balanced"]),
        **{k: expit(z + v) for k, v in r["operating_points"].items()},
    }
    masks = {
        "all": np.ones(len(y), bool),
        "quiet": q,
        "early": a < 0,
        "late": a > 0,
        "active": ~q,
    }
    for k in ("all", "quiet"):
        m = masks[k]
        for tag, table in (
            ("public", old["holdout"]["public"]),
            ("chase", old["holdout"]["balanced"]),
            ("pooled", pool["holdout"]),
        ):
            validate(y[m], values[tag][m], table[k])
    r["n"] = old["n"]
    r["goals"] = old["goals"]
    r["holdout"] = {
        name: {
            k: {**metrics(y[m], p[m]), "ap": average_precision(y[m], p[m])}
            for k, m in masks.items()
        }
        for name, p in values.items()
    }
    r["holdout_single"] = single(y, scores, q, a)
    r["budgets"] = {}
    for k, m in masks.items():
        n = old["budgets"][k]["k"]
        r["budgets"][k] = {
            "k": n,
            "hits": {name: true_at_budget(y[m], p[m], n) for name, p in values.items()},
        }
    table = r["holdout"]
    r["promote"] = bool(
        table["balanced"]["all"]["auroc"] >= table["pooled"]["all"]["auroc"] + 0.0005
        and table["balanced"]["quiet"]["auroc"] >= table["chase"]["quiet"]["auroc"]
    )
    print(table["balanced"], r["budgets"]["all"], r["promote"], flush=True)
    np.save(OUT / "balanced.npy", values["balanced"])
    r["bootstrap"] = {
        name: {
            k: compare(y[m], values[name][m], values["balanced"][m], g[m])
            for k, m in (("all", masks["all"]), ("quiet", q))
        }
        for name in ("public", "chase", "pooled")
    }
    write(OUT / "evaluation.json", r)


def make_manifest(root, ids):
    OUT.mkdir(exist_ok=True, parents=True)
    with (root / "task3/manifests/train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as h:
        paths = {row["record_id"]: row["fhr_path"] for row in csv.DictReader(h)}
    manifest = OUT / "holdout.csv"
    with manifest.open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["record_id", "fhr_path"])
        writer.writerows((key, paths[key]) for key in ids)
    return manifest


def verify(d, root, existing, published):
    folder = RESULTS if published else OUT
    r = read(folder / ("deep.json" if published else "evaluation.json"))
    model = folder / "deep_eval.pt"
    if digest(model) != r["models"]["eval"]:
        raise ValueError("Different model")
    idx = d.test
    with np.load(CACHE) as src:
        ids = src["ids"][idx].tolist()
    target = OUT / "replay"
    if not existing:
        manifest = make_manifest(root, ids)
        predict_manifest(manifest, root, target, model=model, batch_size=32)
    p = probabilities(target / "task3/classification.jsonl", ids)
    y = d.y[idx]
    for k, m in (
        ("all", np.ones(len(y), bool)),
        ("quiet", d.x[idx, LEVEL] <= r["cutoff"]),
    ):
        expected = r["holdout"]["balanced"][k]
        validate(y[m], p[m], expected)
        np.testing.assert_allclose(
            average_precision(y[m], p[m]), expected["ap"], atol=1e-6
        )
        b = r["budgets"][k]
        np.testing.assert_equal(
            true_at_budget(y[m], p[m], b["k"]), b["hits"]["balanced"]
        )
    if published:
        full = RESULTS.parent.parent / "checkpoints/task3_deep.pt"
        if (
            digest(full) != r["models"]["full"]
            or digest(RESULTS / "deep_study.pt") != r["models"]["study"]
        ):
            raise ValueError("Published checkpoint changed")
    else:
        raw = np.load(OUT / "balanced.npy")
        np.testing.assert_allclose(p, raw, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(p >= 0.5, raw >= 0.5)
        r["replay"] = {
            "windows": len(p),
            "max_abs_error": float(abs(p - raw).max()),
            "class_disagreements": 0,
        }
        r["models"].update(read(OUT / "full.json"))
        for key, name in (("full", "task3_deep.pt"), ("study", "deep_study.pt")):
            if digest(OUT / name) != r["models"][key]:
                raise ValueError(name)
        write(OUT / "deep.json", r)
    print("Verified", len(y), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "refit", "evaluate", "verify"))
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--existing", action="store_true")
    parser.add_argument("--published", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "verify":
        verify(Data(), args.input_root, args.existing, args.published)
    else:
        {"freeze": freeze, "refit": refit, "evaluate": evaluate}[args.stage](Data())
