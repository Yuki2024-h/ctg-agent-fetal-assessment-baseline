"""Freeze single-window rankings on calibration groups before any holdout comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .chase_policy import select
from .chase_scores import EXPERTS, extract, load_new
from .evaluation import metrics
from .hard import OUT
from .predict import predict_manifest
from .quiet_data import LEVEL
from .rank_direct import DIRECT
from .rank_experiment import digest
from .rank_policy import columns, predict
from .rank_scores import SHIFTED
from .refine import HERE, RESULTS, read, weights, write
from .research import CACHE, UPGRADE, Data
from .train import save_checkpoint
from .upgrade import KEYS, compare
from .verify_quiet import true_at_budget
from .verify_rank import average_precision
from .verify_refinement import probabilities, validate


def package(base, extra, recipe):
    prev = base["branches"]
    names = recipe["names"]
    if prev != names[: len(prev)] or len(names) != len(set(names)):
        raise ValueError("Branch order mismatch")
    states = base["extension"]["experts"]
    branch = {
        k: {**v, "radius": 2 if recipe["average"] and k in SHIFTED else 0}
        for k, v in states.items()
    }
    for k in names[len(prev) :]:
        branch[k] = extra[k]
    return {
        **base,
        "branches": names,
        "extension": {**base["extension"], "experts": branch},
        **{k: recipe[k] for k in ("blend", "phase_blend", "correction")},
    }


def individual(scores, y, q):
    return {
        k: {
            part: metrics(y[m], expit(scores[k][m]))["auroc"]
            for part, m in (("all", np.ones(len(y), bool)), ("quiet", q))
        }
        for k in EXPERTS
    }


def freeze(d, reuse):
    old = read(RESULTS / "rank.json")
    scores = extract(d, EXPERTS, "cal", reuse)
    idx = d.ca
    low = d.x[idx, LEVEL] <= old["cutoff"]
    y = d.y[idx]
    choice, cv, recipe = select(scores, EXPERTS, y, d.phase[idx], d.groups[idx], low)
    np.testing.assert_allclose(
        cv["shift_previous_pair"]["all"]["auroc"],
        old["cv"][old["choice"]]["all"]["auroc"],
        atol=1e-7,
    )
    models = load_new(d, False, EXPERTS)
    base = weights(RESULTS / "rank_eval.pt")
    report = {
        "selection": "Five overlap-group folds on calibration. Among new proposal routes maximize 85% overall and 15% quiet AUROC. Previous and matched-control routes are diagnostics.",
        "promotion": "Require higher overall AUROC than both V5 versions and no loss in quiet AUROC relative to default V5. Otherwise keep rank as default.",
        "choice": choice,
        "cv": cv,
        "recipe": recipe,
        "cutoff": old["cutoff"],
        "operating_points": old["operating_points"],
        "calibration_single_auroc": individual(scores, y, low),
        "dev_hashes": {k: digest(OUT / f"dev_{k}.pt") for k in EXPERTS},
        "models": {
            "eval": save_checkpoint(
                OUT / "chase_eval.pt", package(base, models, recipe)
            )
        },
    }
    write(OUT / "frozen.json", report)
    print(choice, cv[choice], flush=True)


def refit(d):
    report = read(OUT / "frozen.json")
    full = load_new(d, True, EXPERTS)
    model = package(
        weights(HERE.parent / "checkpoints/task3_rank.pt"), full, report["recipe"]
    )
    info = {
        "full": save_checkpoint(OUT / "task3_chase.pt", model),
        "study": save_checkpoint(
            OUT / "chase_study.pt", {"dev": load_new(d, False, EXPERTS), "full": full}
        ),
    }
    write(OUT / "full.json", info)
    print(info, flush=True)


def evaluate(d, reuse):
    r = read(OUT / "frozen.json")
    if digest(OUT / "chase_eval.pt") != r["models"]["eval"] or any(
        digest(OUT / f"dev_{k}.pt") != r["dev_hashes"][k] for k in EXPERTS
    ):
        raise ValueError("Development weights changed after selection")
    scores = extract(d, EXPERTS, "test", reuse)
    idx = d.test
    y, a, g = d.y[idx], d.phase[idx], d.groups[idx]
    q = d.x[idx, LEVEL] <= r["cutoff"]
    old = read(RESULTS / "rank.json")

    def margin(recipe):
        return predict(columns(scores, recipe), a, recipe)

    z = margin(r["recipe"])
    v = old["operating_points"]["balanced"]
    values = {
        "public": np.load(UPGRADE / "public.npy")[idx],
        "rank": expit(margin(old["recipe"]) + v),
        "rank_direct": expit(margin(read(DIRECT)["recipe"]) + v),
        **{name: expit(z + offset) for name, offset in r["operating_points"].items()},
    }
    masks = {
        "all": np.ones(len(y), bool),
        "quiet": q,
        "active": ~q,
        "early": a < 0,
        "late": a > 0,
    }
    for name, mask in masks.items():
        validate(y[mask], values["rank"][mask], old["holdout"]["balanced"][name])
        validate(y[mask], values["public"][mask], old["holdout"]["public"][name])
        validate(
            y[mask],
            values["rank_direct"][mask],
            read(RESULTS / "rank_replay.json")["exploratory_single_view"][name],
        )
    r["holdout_single_auroc"] = individual(scores, y, q)
    r["n"] = old["n"]
    r["holdout"] = {
        k: {
            name: {**metrics(y[m], p[m]), "ap": average_precision(y[m], p[m])}
            for name, m in masks.items()
        }
        for k, p in values.items()
    }
    r["budgets"] = {}
    for name, m in masks.items():
        n = old["budgets"][name]["k"]
        r["budgets"][name] = {
            "k": n,
            "true_positives": {
                k: true_at_budget(y[m], p[m], n) for k, p in values.items()
            },
        }
    table = r["holdout"]
    r["promote"] = bool(
        table["balanced"]["all"]["auroc"]
        > max(table[k]["all"]["auroc"] for k in ("rank", "rank_direct"))
        and table["balanced"]["quiet"]["auroc"] >= table["rank"]["quiet"]["auroc"]
    )
    r["goals"] = {
        str(pct): {k: table["public"]["all"][k] * (1 + pct / 100) for k in KEYS}
        for pct in (5, 15)
    }
    np.save(OUT / "balanced.npy", values["balanced"])
    print(table["balanced"], r["budgets"]["all"], r["promote"], flush=True)
    r["bootstrap"] = {
        k: {
            part: compare(y[m], values[k][m], values["balanced"][m], g[m])
            for part, m in (("all", masks["all"]), ("quiet", q))
        }
        for k in ("public", "rank", "rank_direct")
    }
    for name in (
        "completion_context",
        "completion",
        "native_rate_summary",
        "residual_rank",
        "residual_rank_control",
    ):
        r[name] = read(OUT / f"{name}.json")
    write(OUT / "evaluation.json", r)


def verify(root, existing=False, published=False, pooled=False):
    folder = RESULTS if published else OUT
    r = read(folder / "chase.json" if published else OUT / "evaluation.json")
    if pooled:
        pool = read(folder / "pool.json")
        r["models"] = pool["models"]
        r["holdout"]["balanced"] = pool["holdout"]
        for key in ("all", "quiet"):
            r["budgets"][key]["true_positives"]["balanced"] = pool["holdout"][key][
                "hits"
            ]
    model = folder / ("pooled_eval.pt" if pooled else "chase_eval.pt")
    if digest(model) != r["models"]["eval"]:
        raise ValueError("Changed model")
    d = Data()
    target = OUT / ("pooled_replay" if pooled else "replay")
    if not existing:
        import csv

        with np.load(CACHE) as src:
            ids = src["ids"][d.test].tolist()
        with (root / "task3/manifests/train.csv").open(
            encoding="utf-8-sig", newline=""
        ) as h:
            paths = {row["record_id"]: row["fhr_path"] for row in csv.DictReader(h)}
        OUT.mkdir(parents=True, exist_ok=True)
        manifest = OUT / "holdout.csv"
        with manifest.open("w", encoding="utf-8", newline="") as h:
            writer = csv.writer(h)
            writer.writerow(["record_id", "fhr_path"])
            writer.writerows((k, paths[k]) for k in ids)
        predict_manifest(manifest, root, target, model=model, batch_size=32)
    with np.load(CACHE) as src:
        ids = src["ids"][d.test].tolist()
    p = probabilities(target / "task3/classification.jsonl", ids)
    y = d.y[d.test]
    low = d.x[d.test, LEVEL] <= r["cutoff"]
    result: dict[str, int | float] = {"windows": len(y)}
    for part, m in (("all", np.ones(len(y), bool)), ("quiet", low)):
        expected = r["holdout"]["balanced"][part]
        validate(y[m], p[m], expected)
        np.testing.assert_allclose(
            average_precision(y[m], p[m]), expected["ap"], atol=1e-6
        )
        b = r["budgets"][part]
        np.testing.assert_equal(
            true_at_budget(y[m], p[m], b["k"]), b["true_positives"]["balanced"]
        )
    if not published:
        cached = np.load(OUT / ("pool.npy" if pooled else "balanced.npy"))
        np.testing.assert_allclose(p, cached, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(p >= 0.5, cached >= 0.5)
        result.update(max_abs_error=float(abs(p - cached).max()), class_disagreements=0)
        if pooled:
            record = read(OUT / "pool.json")
            if digest(OUT / "task3_pooled.pt") != record["models"]["full"]:
                raise ValueError("Changed release artifact")
            record["replay"] = result
            write(OUT / "pool.json", record)
            print(result, flush=True)
            return
        r["models"].update(read(OUT / "full.json"))
        for k, name in (("full", "task3_chase.pt"), ("study", "chase_study.pt")):
            if digest(OUT / name) != r["models"][k]:
                raise ValueError("Changed release artifact")
        r["replay"] = result
        write(OUT / "chase.json", r)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "refit", "verify"))
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse matching local scores or existing raw replay",
    )
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--published",
        action="store_true",
        help="Replay the published development checkpoint",
    )
    parser.add_argument(
        "--pooled", action="store_true", help="Verify the exploratory pooled variant"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "verify":
        verify(args.input_root, args.reuse, args.published, args.pooled)
    elif args.stage == "refit":
        refit(Data())
    else:
        {"freeze": freeze, "evaluate": evaluate}[args.stage](Data(), args.reuse)
