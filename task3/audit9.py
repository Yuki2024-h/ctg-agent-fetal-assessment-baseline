"""Replay published single-record checkpoints or assemble local aggregate reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .audit8 import difference, scores
from .deep_experiment import make_manifest
from .limit9 import collect
from .phase9 import decompose, ordered_bound
from .predict import predict_manifest
from .quiet_data import LEVEL, cutoff
from .rank_experiment import digest
from .refine import RESULTS, read, write
from .research import CACHE, UPGRADE, Data
from .stage9 import OUT, ledger
from .upgrade import compare
from .verify_refinement import probabilities, validate

REPLAY = {"marginal": "marginal_replay", "minute": "minute_replay"}
SCREENS = (
    "conditional",
    "conditional_normal",
    "conditional_projection",
    "impulse",
    "dynamics",
    "dynamics_residual",
    "dynamics_weight",
    "dynamics_path",
    "adapt",
    "slack",
    "copula",
    "forest",
    "influence",
    "cubature",
    "routing",
    "latent",
    "innovation",
    "crop",
    "transport",
    "temporal_routing",
)


def masks(d):
    a = d.phase[d.test]
    return {
        "all": np.ones(len(a), bool),
        "early": a < 0,
        "late": a > 0,
        "quiet": d.x[d.test, LEVEL] <= cutoff(d),
    }


def replay(d, root, models, existing=False):
    with np.load(CACHE) as src:
        ids = src["ids"][d.test].tolist()
    manifest = None if existing else make_manifest(root, ids)
    for name, folder in REPLAY.items():
        model = RESULTS / f"{name}_eval.pt"
        full = RESULTS.parent.parent / f"checkpoints/task3_{name}.pt"
        if (
            digest(model) != models[name]["eval"]
            or digest(full) != models[name]["full"]
        ):
            raise ValueError("Changed checkpoint")
        target = OUT / folder
        if manifest is not None:
            predict_manifest(manifest, root, target, model=model, batch_size=32)
        yield name, probabilities(target / "task3/classification.jsonl", ids)


def verify(d, root, existing):
    ref = read(RESULTS / "transfer9.json")
    if ref["wave_sha256"] != d.digest:
        raise ValueError("Different input set")
    y = d.y[d.test]
    for name, p in replay(d, root, ref["models"], existing):
        for group, m in masks(d).items():
            target = ref["holdout"][name][group]
            validate(y[m], p[m], target)
            result = scores(y[m], p[m], target["budget"])
            for key in ("hits", "ap"):
                if not np.isclose(result[key], target[key], atol=1e-6, rtol=0):
                    raise ValueError(f"Unexpected {key}")
            print(name, group, result, flush=True)


def summarize(d, root, existing):
    models = {
        "marginal": read(OUT / "marginal_models.json"),
        "minute": {
            t: read(OUT / f"minute_{t}.json")["sha256"] for t in ("eval", "full")
        },
    }
    i = d.test
    y, a, g = d.y[i], d.phase[i], d.groups[i]
    if read(UPGRADE / "reference.json")["wave_sha256"] != d.digest:
        raise ValueError("Changed input cache")
    public = np.load(UPGRADE / "public.npy")[i]
    m = masks(d)
    budgets = read(RESULTS / "deep.json")["budgets"]
    cal = {}
    pred = {"public": public}
    checks = {}
    with np.load(OUT / "minute.npz") as cache:
        if str(cache["digest"]) != d.digest:
            raise ValueError("Changed cache")
        for part, idx in (("cal", d.ca), ("test", i)):
            z = collect(d, part)
            np.testing.assert_array_equal(idx, cache[part + "_indices"])
            prior = z["prior"]
            student = z["conditional_normal_student"]
            direct = z["conditional_control"]
            raw = {
                "tangent": prior,
                "direct": direct,
                "student": student,
                "direct_blend": 0.5 * (direct + prior),
                "marginal": 0.5 * (student + prior),
                "minute": cache[part],
            }
            if part == "cal":
                cal = {k: ledger(d, idx, v) for k, v in raw.items()}
            else:
                pred.update({k: expit(v + 0.2) for k, v in raw.items()})
    for name, p in replay(d, root, models, existing):
        checks[name] = difference(p, pred[name])
        pred[name] = p
    results = {
        k: {label: scores(y[j], v[j], budgets[label]["k"]) for label, j in m.items()}
        for k, v in pred.items()
    }
    base = results["public"]["all"]["auroc"]
    contrasts = {}
    for first, second in (
        ("public", "minute"),
        ("tangent", "minute"),
        ("marginal", "minute"),
        ("direct", "student"),
    ):
        contrasts[f"{second}_vs_{first}"] = {
            label: compare(y[j], pred[first][j], pred[second][j], g[j])
            for label, j in m.items()
            if label in ("all", "early") or first == "public"
        }
    report = {
        "scope": "Single-window inference on public training data. Repeated development split. Fusion recipes chosen after examining holdout performance.",
        "wave_sha256": d.digest,
        "models": models,
        "replay": checks,
        "split": {
            "seed": 18457,
            "train": len(d.tr),
            "calibration": len(d.ca),
            "holdout": len(y),
            "holdout_groups": len(np.unique(g)),
            "quiet_cutoff": float(cutoff(d)),
        },
        "targets": {str(k): base * (1 + k / 100) for k in (5, 15)},
        "calibration": cal,
        "holdout": results,
        "bootstrap": "500 paired resamples of overlap groups. No correction for model selection.",
        "contrasts": contrasts,
        "crossfit_readout_only": read(OUT / "replicate.json"),
        "forecastability": read(OUT / "visibility.json"),
        "diagnostics": {
            "tangent": read(OUT / "prior.json"),
            "minute_blocks": decompose(y, a, pred["minute"]),
            "minute_upper_within_order_fixed": ordered_bound(y, a, pred["minute"]),
            "mixtures": read(OUT / "limit.json"),
        },
    }
    print(
        contrasts["minute_vs_public"]["all"],
        contrasts["minute_vs_tangent"]["all"],
        flush=True,
    )
    write(RESULTS / "transfer9.json", report)


def export_screens():
    screens = {name: read(OUT / f"{name}.json") for name in SCREENS}
    write(RESULTS / "screens9.json", screens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--existing", action="store_true", help="Check locally replayed JSONL outputs"
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="Build aggregate reports from the research caches",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    (summarize if args.assemble else verify)(Data(), args.input_root, args.existing)
    if args.assemble:
        export_screens()
