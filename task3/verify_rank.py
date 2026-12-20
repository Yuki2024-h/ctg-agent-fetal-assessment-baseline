"""Audit V5 against V4 and the public checkpoint at identical alert budgets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .cadence import phase
from .evaluation import metrics, split
from .predict import predict_manifest
from .quiet_data import LEVEL
from .rank_experiment import digest
from .rank_scores import OUT
from .refine import RESULTS, read, write
from .research import CACHE, UPGRADE
from .upgrade import compare
from .verify_quiet import true_at_budget
from .verify_refinement import probabilities, validate


def average_precision(y, p):
    """Non-interpolated precision averaged over recall increments with tied blocks."""
    order = np.argsort(-p)
    ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    tp = np.cumsum(y[order], dtype=float)[ends]
    return float(np.diff(np.r_[0, tp]) @ (tp / (ends + 1)) / tp[-1])


def replay(root, existing):
    ref = read(RESULTS / "rank.json")
    model = RESULTS / "rank_eval.pt"
    if digest(model) != ref["models"]["eval"]:
        raise ValueError("Changed evaluation checkpoint")
    with np.load(CACHE) as data:
        indices = split(data["groups"])[2]
        groups = data["groups"][indices]
        ids = data["ids"][indices].tolist()
        y = data["y"][indices]
        low = data["X"][indices, LEVEL] <= ref["cutoff"]
    waves = np.load(CACHE.with_suffix(".waves.npy"), mmap_mode="r")
    a = np.concatenate([phase(waves[i]) for i in np.array_split(indices, 50)])
    OUT.mkdir(parents=True, exist_ok=True)
    current = OUT / "replay"
    prior = OUT.parent / "quiet" / "replay"
    if not existing:
        manifest = OUT / "holdout.csv"
        with (root / "task3/manifests/train.csv").open(encoding="utf-8-sig", newline="") as f:
            paths = {row["record_id"]: row["fhr_path"] for row in csv.DictReader(f)}
        with manifest.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["record_id", "fhr_path"])
            writer.writerows((k, paths[k]) for k in ids)
        predict_manifest(manifest, root, current, model=model, batch_size=32)
        predict_manifest(manifest, root, OUT / "direct", model=model, batch_size=32, direct=True)
        predict_manifest(manifest, root, prior, model=RESULTS / "focus_eval.pt")
    p = probabilities(current / "task3/classification.jsonl", ids)
    direct = probabilities(OUT / "direct/task3/classification.jsonl", ids)
    v4 = probabilities(prior / "task3/classification.jsonl", ids)
    public = np.load(UPGRADE / "public.npy")[indices]
    result = {
        "n": len(ids),
        "average_precision": {},
        "confirmed_budgets": {},
        "exploratory_single_view": {},
        "single_view_bootstrap": {},
    }
    if (OUT / "balanced.npy").exists():
        cached = np.load(OUT / "balanced.npy")
        np.testing.assert_allclose(p, cached, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(p >= 0.5, cached >= 0.5)
        result["max_abs_error"] = float(abs(p - cached).max())
        result["class_disagreements"] = 0
    for k, m in (
        ("all", np.ones(len(ids), bool)),
        ("quiet", low),
        ("active", ~low),
        ("early", a < 0),
        ("late", a > 0),
    ):
        budget = ref["budgets"][k]
        ap, hits = {}, {}
        for name, pred in (("balanced", p), ("focus", v4), ("public", public)):
            validate(y[m], pred[m], ref["holdout"][name][k])
            hits[name] = true_at_budget(y[m], pred[m], budget["k"])
            ap[name] = average_precision(y[m], pred[m])
        if hits != budget["true_positives"]:
            raise ValueError("Prediction order differs at fixed alert count")
        values = metrics(y[m], direct[m])
        hits["rank_direct"] = true_at_budget(y[m], direct[m], budget["k"])
        ap["rank_direct"] = average_precision(y[m], direct[m])
        if k in ("all", "quiet"):
            ablated = ref["post_selection_ablations"]["without_averaging"][k]
            if (
                abs(ablated["auroc"] - values["auroc"]) > 1e-6
                or ablated["true_positives_at_k"] != hits["rank_direct"]
            ):
                raise ValueError("Single-view results differ from the ablation")
            result["single_view_bootstrap"][k] = {
                name: compare(y[m], baseline[m], direct[m], groups[m])
                for name, baseline in (("focus", v4), ("public", public))
            }
        result["exploratory_single_view"][k] = values
        result["average_precision"][k] = ap
        result["confirmed_budgets"][k] = {"k": budget["k"], "true_positives": hits}
    write(OUT / "rank_replay.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--existing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.input_root, args.existing)
