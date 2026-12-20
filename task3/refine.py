"""Calibrate candidate ensembles on development groups before holdout evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .diagnostics import limits
from .ensemble import Ensemble
from .evaluation import metrics
from .fusion import Additional, EventPredictors, adjusted_margin, risk_logit
from .research import CACHE, ROOT, UPGRADE, Data
from .train import save_checkpoint
from .upgrade import KEYS, candidate, compare
from .wave_ssl import Predictor as WavePredictor

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
EXPERTS = ("ssl", "distill", "noise", "trajectory")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_states(data, full=False):
    prefix = "full" if full else "dev"
    base = weights(
        HERE.parent / "checkpoints/task3_hybrid.pt" if full else RESULTS / "hybrid_eval.pt"
    )
    experts = {k: weights(ROOT / f"{prefix}_{k}.pt") for k in EXPERTS}
    if (
        data.task2 != base["extension"]["task2_sha256"]
        or data.digest != read(UPGRADE / "reference.json")["wave_sha256"]
        or any(s["digest"] != data.digest for s in experts.values())
    ):
        raise ValueError("Inconsistent training caches or segmentation checkpoint")
    return base, experts


def forward(d, ids, base, experts, control_state=None):
    """Use the same float32 sequences as production for every evaluation branch."""
    old = Ensemble(base["models"])
    events = EventPredictors(base["extension"], "cpu")
    extra = Additional(experts, "cpu")
    if control_state is None:
        control_state = weights(ROOT / "dev_ssl_control.pt")
    control = WavePredictor(control_state)
    native = np.load(UPGRADE / "public.npy")
    with np.load(CACHE) as source:
        tokens = source["tokens"]
    detail = np.load(UPGRADE / "signal.npy", mmap_mode="r")
    batches = []
    for start in range(0, len(ids), 64):
        i = ids[start : start + 64]
        w, a, x = d.waves[i], d.phase[i], d.x[i]
        t = np.concatenate([tokens[i], detail[i]], axis=1)
        first = old.logits(x[:, : len(base["names"])], tokens[i], w)
        second = events.logits(x, t, a)
        batches.append(
            np.column_stack(
                [
                    first,
                    second,
                    risk_logit(native[i]),
                    extra.logits(w, x, t, a),
                    control.logits(w, t, a),
                ]
            )
        )
    scores = np.vstack(batches)
    names = (*base["branches"], *experts, "ssl_control")
    if scores.shape != (len(ids), len(names)) or not np.isfinite(scores).all():
        raise ValueError("Invalid expert predictions")
    return dict(zip(names, scores.T, strict=True))


def matrix(logits, names):
    return np.column_stack([logits[k] for k in names])


def margin(x, a, params, correction):
    return adjusted_margin(x @ params[:-1] + params[-1], a, correction)


def oof(x, y, groups, a):
    result = np.empty(len(y))
    for fold in np.array_split(np.random.default_rng(5).permutation(np.unique(groups)), 5):
        valid = np.isin(groups, fold)
        fit = candidate(x[~valid], y[~valid], a[~valid])
        result[valid] = margin(x[valid], a[valid], *fit)
    return result


def decision(y, z):
    """Smooth the F1 and normalized MCC utility over adjacent operating points."""
    grid = np.arange(-5, 8) * 0.05
    scores = [metrics(y, expit(z + d)) for d in grid]
    utility = np.array([r["f1"] + r["normalized_mcc"] for r in scores]) - 0.06 * grid**2
    smooth = np.convolve(utility, [1, 2, 3, 2, 1], mode="valid")
    return float(grid[2:-2][np.argmax(smooth)])


def package(base, states, recipe):
    selected = recipe["additional"]
    if list(base["branches"]) + selected != recipe["branches"]:
        raise ValueError("Unexpected base model")
    ext = {**base["extension"], "experts": {k: states[k] for k in selected}}
    return {
        **base,
        "format": 3,
        "extension": ext,
        **{k: recipe[k] for k in ("branches", "blend", "correction", "shift")},
    }


def export(name, full):
    """Rebuild a secondary ensemble without consuming the training data."""
    report = read(RESULTS / "refinement.json")
    artifact = RESULTS / "ablation.pt"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != report["checkpoint_sha256"]["ablation"]:
        raise ValueError("Ablation bundle differs from report")
    base = weights(
        HERE.parent / "checkpoints/task3_hybrid.pt" if full else RESULTS / "hybrid_eval.pt"
    )
    label = "full" if full else "dev"
    params = package(base, weights(artifact)[label], report["secondary_recipes"][name])
    if name == "all":
        path = ROOT / ("task3_combined.pt" if full else "combined_eval.pt")
    else:
        path = ROOT / f"{name}_{label}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, params)
    return path


def calibrate(d):
    base, states = load_states(d)
    idx = d.ca
    y, g, a = d.y[idx], d.groups[idx], d.phase[idx]
    scores = forward(d, idx, base, states)
    names = base["branches"]
    choices = {"v2": (), **{k: (k,) for k in EXPERTS}, "three": EXPERTS[:3], "all": EXPERTS}
    results = {}
    predictions = {}
    for name, extra in choices.items():
        z = oof(matrix(scores, (*names, *extra)), y, g, a)
        predictions[name] = z
        results[name] = metrics(y, expit(z))
        print(name, results[name], flush=True)

    # Select by ranking and calibration, without any holdout-derived thresholds.
    def make_recipe(key):
        branches = [*names, *choices[key]]
        params, correction = candidate(matrix(scores, branches), y, a)
        # Omit zero-weight additions from runtime without changing the learned margin.
        keep = [j for j, k in enumerate(branches) if k in names or params[j] > 0]
        return {
            "choice": key,
            "branches": [branches[j] for j in keep],
            "additional": [branches[j] for j in keep if branches[j] not in names],
            "blend": params[keep + [-1]].tolist(),
            "correction": correction.tolist(),
            "shift": decision(y, predictions[key]),
        }

    best = max(results, key=lambda k: results[k]["auroc"] - results[k]["brier"])
    recipe = make_recipe(best)
    shift = recipe["shift"]
    report = {
        "protocol": "Fit on 18404 windows. Five-fold grouped stack selection on 2630 calibration windows. Reused 5260-window development holdout.",
        "selection": "maximize grouped OOF AUROC minus Brier, then smooth the sum of F1 and normalized MCC with a quadratic logit-shift penalty",
        "single_calibration": {k: metrics(y, expit(v)) for k, v in scores.items()},
        "calibration_group_cv": results,
        "recipe": recipe,
        "secondary_recipes": {key: make_recipe(key) for key in ("three", "all")},
        "operating_point_calibration": metrics(y, expit(predictions[best] + shift)),
        "train_only": {
            "teacher_oof": states["distill"]["teacher_oof"],
            "noise": read(ROOT / "dev_noise.json"),
            "ssl_loss": read(ROOT / "dev_ssl.json")["pretrain"],
        },
        "checkpoint_sha256": {},
    }
    report["checkpoint_sha256"]["eval"] = save_checkpoint(
        ROOT / "refined_eval.pt", package(base, states, recipe)
    )
    full_base, full_states = load_states(d, True)
    report["checkpoint_sha256"]["full"] = save_checkpoint(
        ROOT / "task3_refined.pt", package(full_base, full_states, recipe)
    )
    report["checkpoint_sha256"]["ablation"] = save_checkpoint(
        ROOT / "ablation.pt",
        {"dev": states, "full": full_states, "control": weights(ROOT / "dev_ssl_control.pt")},
    )
    combined = report["secondary_recipes"]["all"]
    save_checkpoint(ROOT / "combined_eval.pt", package(base, states, combined))
    save_checkpoint(ROOT / "task3_combined.pt", package(full_base, full_states, combined))
    print(recipe, report["operating_point_calibration"], flush=True)
    write(ROOT / "selection.json", report)


def evaluate(d):
    report = read(ROOT / "selection.json")
    model = ROOT / "refined_eval.pt"
    if hashlib.sha256(model.read_bytes()).hexdigest() != report["checkpoint_sha256"]["eval"]:
        raise ValueError("Frozen evaluation checkpoint changed")
    frozen = weights(model)
    base, states = load_states(d)
    idx = d.test
    scores = forward(d, idx, base, states)
    y, g, a = d.y[idx], d.groups[idx], d.phase[idx]

    def predict(state):
        return margin(
            matrix(scores, state["branches"]), a, np.asarray(state["blend"]), state["correction"]
        )

    v2 = expit(predict(base))
    native = np.load(UPGRADE / "public.npy")[idx]
    reference = read(RESULTS / "comparison.json")["holdout"]
    for name, p in (("hybrid", v2), ("public_native_replay", native)):
        current = metrics(y, p)
        if any(abs(current[k] - reference[name][k]) > 1e-6 for k in KEYS):
            raise ValueError("Baseline replay mismatch")
    raw = predict(frozen)
    prediction = expit(raw + frozen["shift"])
    np.save(ROOT / "holdout.npy", prediction)
    rows = {
        "public": metrics(y, native),
        "v2": metrics(y, v2),
        "refined_unshifted": metrics(y, expit(raw)),
        "refined": metrics(y, prediction),
    }
    report["holdout"] = rows
    report["secondary_holdout"] = {
        k: metrics(y, expit(predict(r) + r["shift"]))
        for k, r in report["secondary_recipes"].items()
    }
    report["single_holdout"] = {
        k: metrics(y, expit(scores[k])) for k in ("interval_net", "ssl_control", *EXPERTS)
    }
    report["target"] = {k: 1.15 * rows["public"][k] for k in KEYS}
    report["retrospective_threshold_limits"] = limits(y, prediction)
    print(rows, flush=True)
    report["paired_deltas"] = {
        k: compare(y, p, prediction, g) for k, p in (("vs_public", native), ("vs_v2", v2))
    }
    report["by_phase"] = {
        k: {
            n: metrics(y[a == s], p[a == s])
            for n, p in (("public", native), ("v2", v2), ("refined", prediction))
        }
        for k, s in (("early", -1), ("late", 1))
    }
    write(ROOT / "refinement.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--export", choices=("all", "three"))
    parser.add_argument("--full", action="store_true", help="Export a full-data secondary model")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.export:
        print(export(args.export, args.full))
    elif args.full:
        parser.error("--full applies only to --export")
    else:
        (evaluate if args.evaluate else calibrate)(Data())
