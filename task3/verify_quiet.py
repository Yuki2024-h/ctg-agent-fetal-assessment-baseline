"""Replay the selected model from raw files and separate ranking from alert volume."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from .evaluation import split
from .predict import predict_manifest
from .quiet_data import LEVEL, OUT
from .refine import RESULTS, read, write
from .research import CACHE, ROOT, UPGRADE
from .verify_refinement import probabilities, validate


def true_at_budget(y, p, budget):
    """Expected positives at a fixed alert count, splitting ties uniformly."""
    if budget == 0:
        return 0.0
    cut = np.partition(p, -budget)[-budget]
    better = p > cut
    tied = p == cut
    return float(y[better].sum() + (budget - int(better.sum())) * y[tied].mean())


def audit(root, existing):
    report = read(RESULTS / "quiet.json")
    model = RESULTS / "focus_eval.pt"
    if hashlib.sha256(model.read_bytes()).hexdigest() != report["models"]["eval"]:
        raise ValueError("Evaluation checkpoint differs from trained model")
    with np.load(CACHE) as c:
        ix = split(c["groups"])[2]
        ids = c["ids"][ix].tolist()
        y = c["y"][ix]
        quiet = c["X"][ix, LEVEL] <= report["cutoff"]
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "replay"
    if not existing:
        with (root / "task3/manifests/train.csv").open(encoding="utf-8-sig", newline="") as f:
            source = {r["record_id"]: r["fhr_path"] for r in csv.DictReader(f)}
        manifest = OUT / "holdout.csv"
        with manifest.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["record_id", "fhr_path"])
            writer.writerows((key, source[key]) for key in ids)
        predict_manifest(manifest, root, output, model=model)
        predict_manifest(manifest, root, ROOT / "combined", model=RESULTS / "combined_eval.pt")
    p = probabilities(output / "task3/classification.jsonl", ids)
    results = {
        "n": len(y),
        "diagnostic": "Per-slice top k with k equal to the focus alert count. No model tuning.",
        "slices": {},
    }
    if (OUT / "balanced.npy").is_file():
        cached = np.load(OUT / "balanced.npy")
        difference = float(np.max(np.abs(p - cached)))
        if difference > 1e-5 or np.any((p >= 0.5) != (cached >= 0.5)):
            raise ValueError("Raw inference differs from model selection pipeline")
        results.update(max_abs_error=difference, class_disagreements=0)
    previous = probabilities(ROOT / "combined/task3/classification.jsonl", ids)
    public = np.load(UPGRADE / "public.npy")[ix]
    for key, keep in (("all", np.ones(len(y), bool)), ("quiet", quiet), ("active", ~quiet)):
        for name, pred in (("balanced", p), ("v3", previous), ("public", public)):
            validate(y[keep], pred[keep], report["holdout"][name][key])
        alerts = int((p[keep] >= 0.5).sum())
        results["slices"][key] = {
            "alerts": alerts,
            "true_positive_at_budget": {
                name: true_at_budget(y[keep], model_scores[keep], alerts)
                for name, model_scores in (("public", public), ("v3", previous), ("balanced", p))
            },
        }
    write(OUT / "quiet_replay.json", results)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--existing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit(args.input_root, args.existing)
