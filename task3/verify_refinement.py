"""Replay the two published evaluation checkpoints from a label-free manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .diagnostics import limits
from .evaluation import metrics, split
from .predict import predict_manifest
from .refine import HERE, RESULTS, read, write
from .research import CACHE, ROOT, UPGRADE
from .upgrade import KEYS, compare


def probabilities(path, identifiers):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [row["record_id"] for row in rows] != identifiers:
        raise ValueError("Unexpected output order or missing records")
    for row in rows:
        if (
            set(row) != {"record_id", "risk_probability", "risk_class"}
            or not 0 <= row["risk_probability"] <= 1
            or int(row["risk_probability"] >= 0.5) != row["risk_class"]
        ):
            raise ValueError("Invalid Task 3 output")
    return np.array([row["risk_probability"] for row in rows])


def validate(y, p, expected):
    measured = metrics(y, p)
    if any(abs(measured[k] - expected[k]) > 1e-6 for k in (*KEYS, "brier", "fp", "fn", "tp", "tn")):
        raise ValueError("Raw replay and cached evaluation differ")
    return measured


def replay(root, existing=False):
    with np.load(CACHE) as c:
        groups = c["groups"]
        train, _, idx = split(groups)
        y = c["y"][idx]
        ids = c["ids"][idx].tolist()
        variability = c["X"][:, c["names"].tolist().index("level_std")]
        low = variability[idx] <= np.median(variability[train])
    with np.load(ROOT / "index.npz") as index:
        alignment = index["alignment"][idx]
    manifest = ROOT / "holdout.csv"
    with (root / "task3/manifests/train.csv").open(encoding="utf-8-sig", newline="") as f:
        files = {row["record_id"]: row["fhr_path"] for row in csv.DictReader(f)}
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "fhr_path"])
        writer.writerows((key, files[key]) for key in ids)
    reference = read(RESULTS / "refinement.json")
    report = {
        "n": len(idx),
        "groups": len(np.unique(groups[idx])),
        "selection": "Combined chosen for deployment after comparing frozen candidates on the reused development holdout.",
        "checkpoint_sha256": {},
        "metrics": {},
    }
    predictions = {}
    for model, folder in (("combined", "combined"), ("refined", "replay")):
        checkpoint = RESULTS / f"{model}_eval.pt"
        full = HERE.parent / "checkpoints" / f"task3_{model}.pt"
        for tag, path in (("eval", checkpoint), ("full", full)):
            report["checkpoint_sha256"][model + "_" + tag] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        output = ROOT / folder
        if not existing:
            predict_manifest(manifest, root, output, model=checkpoint)
        predictions[model] = probabilities(output / "task3/classification.jsonl", ids)
        expected = (
            reference["secondary_holdout"]["all"]
            if model == "combined"
            else reference["holdout"]["refined"]
        )
        report["metrics"][model] = validate(y, predictions[model], expected)
    public = np.load(UPGRADE / "public.npy")[idx]
    v2 = np.load(UPGRADE / "hybrid_holdout.npy")
    p = predictions["combined"]
    report["slices"] = {}
    for key, mask in (
        ("early", alignment < 0),
        ("late", alignment > 0),
        ("low_variability", low),
        ("high_variability", ~low),
    ):
        if len(np.unique(y[mask])) == 2:
            report["slices"][key] = {
                name: metrics(y[mask], value[mask])
                for name, value in (("public", public), ("combined", p))
            }
    report["limits"] = limits(y, p)
    report["paired_deltas"] = {}
    for name, baseline in (("public", public), ("v2", v2)):
        report["metrics"][name] = validate(y, baseline, reference["holdout"][name])
        report["paired_deltas"][name] = compare(y, baseline, p, groups[idx])
    report["target_15pct"] = reference["target"]
    report["met"] = {k: report["metrics"]["combined"][k] >= reference["target"][k] for k in KEYS}
    write(ROOT / "replay.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--existing", action="store_true", help="Verify existing raw CLI output files"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    replay(args.input_root, args.existing)
