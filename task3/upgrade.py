"""Evaluate two prespecified variants, keeping official native replay clearly separated."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .cadence import phase
from .ensemble import BRANCHES, Ensemble
from .evaluation import fit_blend, metrics, split
from .fit_events import load_inputs, token_batch
from .fusion import EVENT_BRANCHES, EventPredictors, adjusted_margin, risk_logit
from .train import save_checkpoint

KEYS = ("auroc", "f1", "normalized_mcc")
BASE = Path(__file__).resolve().parents[1]


def candidate(features, labels, alignment):
    """Shrink phase-specific calibration towards a common probability scale."""
    params = fit_blend(features, labels)
    margin = features @ params[:-1] + params[-1]

    def loss(z):
        h = adjusted_margin(margin, alignment, z)
        return np.mean(np.logaddexp(h, 0) - labels * h) + 0.025 * (z @ z)

    fit = minimize(loss, [0.0, 0.0], bounds=[(-0.45, 0.45), (-0.5, 0.5)])
    if not fit.success:
        raise RuntimeError(fit.message)
    return params, fit.x


def cross_validate(x, y, groups, alignment):
    """Cross-fit only the stacking and calibration stage on the calibration groups."""
    folds = np.array_split(np.random.default_rng(5).permutation(np.unique(groups)), 5)
    report = {}
    for name, view in (("static", np.delete(x, 5, axis=1)), ("interval", x)):
        calibrated = np.zeros(len(y))
        raw = np.zeros(len(y))
        for subset in folds:
            valid = np.isin(groups, subset)
            params, z = candidate(view[~valid], y[~valid], alignment[~valid])
            raw[valid] = view[valid] @ params[:-1] + params[-1]
            calibrated[valid] = adjusted_margin(raw[valid], alignment[valid], z)
        report[name] = metrics(y, expit(raw))
        report[name + "_calibrated"] = metrics(y, expit(calibrated))
    return report


def apply_blend(inputs, params, alignment, correction):
    return expit(adjusted_margin(inputs @ params[:-1] + params[-1], alignment, correction))


def checkpoint(base, extension, params, correction, native_hash=None):
    ext = dict(extension)
    names = (*BRANCHES, *EVENT_BRANCHES)
    if native_hash:
        ext["task3_sha256"] = native_hash
        names = (*names, "public_native")
    return {
        **base,
        "format": 2,
        "extension": ext,
        "branches": names,
        "blend": params.tolist(),
        "shift": 0.0,
        "correction": correction.tolist(),
    }


def compare(y, first, second, groups, repeats=500):
    """Paired resampling of connected overlap groups, using the same rows for both methods."""
    rng = np.random.default_rng(2027)
    _, index, count = np.unique(groups, return_inverse=True, return_counts=True)
    parts = np.split(np.argsort(index), count.cumsum()[:-1])
    before, after = metrics(y, first), metrics(y, second)
    diffs = []
    for _ in range(repeats):
        idx = np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))])
        if np.unique(y[idx]).size < 2:
            continue
        one, two = metrics(y[idx], first[idx]), metrics(y[idx], second[idx])
        diffs.append([two[k] - one[k] for k in KEYS])
    ci = np.percentile(diffs, [2.5, 97.5], axis=0)
    return {
        k: {
            "delta": after[k] - before[k],
            "relative_pct": 100 * (after[k] / before[k] - 1),
            "delta_ci95": ci[:, i].tolist(),
        }
        for i, k in enumerate(KEYS)
    }


def load_extension(folder, label):
    ext = torch.load(folder / f"{label}_events.pt", map_location="cpu", weights_only=True)
    intervals = torch.load(folder / f"{label}_intervals.pt", map_location="cpu", weights_only=True)
    if ext["task2_sha256"] != intervals["task2_sha256"] or len(intervals["nets"]) != len(
        ext["nets"]
    ):
        raise ValueError("Incompatible or incomplete interval models")
    return {**ext, "intervals": intervals["nets"]}


def evaluate(cache, folder, base_eval, device, audit_augmentation=False):
    ref = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    refit = json.loads((folder / "refit.json").read_text(encoding="utf-8"))
    x, y, groups, names, digest, detail = load_inputs(cache, folder)
    with np.load(cache) as c:
        tokens = c["tokens"]
        if str(c["wave_sha256"]) != ref["wave_sha256"]:
            raise ValueError("Reference and feature rows differ")
    waves = np.load(cache.with_suffix(".waves.npy"), mmap_mode="r")
    if hashlib.sha256(waves.data).hexdigest() != ref["wave_sha256"]:
        raise ValueError("Raw waveform digest mismatch")
    _, cal, test = split(groups)
    base = torch.load(base_eval, map_location="cpu", weights_only=True)
    ext = load_extension(folder, "dev")
    if (
        ext["names"] != names
        or digest != ext["task2_sha256"]
        or names[: len(base["names"])] != base["names"]
    ):
        raise ValueError("Check model and event cache alignment")
    old = Ensemble(base["models"], device)
    experts = EventPredictors(ext, device)
    native = np.load(folder / "public.npy")

    def forward(idx):
        result = []
        for i in range(0, len(idx), 96):
            ids = idx[i : i + 96]
            a = old.logits(x[ids, : len(base["names"])], tokens[ids], waves[ids])
            b = experts.logits(x[ids], token_batch(tokens, detail, ids), phase(waves[ids]))
            result.append(np.column_stack([a, b, risk_logit(native[ids])]))
        return np.vstack(result)

    calibration = forward(cal)
    # The non-native model never uses the released Task 3 predictions.
    variants = {"events": 6, "hybrid": 7}
    cal_phase = phase(waves[cal])
    fits = {
        name: candidate(calibration[:, :width], y[cal], cal_phase)
        for name, width in variants.items()
    }
    validation = cross_validate(calibration, y[cal], groups[cal], cal_phase)
    if audit_augmentation:
        aug = torch.load(folder / "dev_aug_intervals.pt", map_location="cpu", weights_only=True)
        if aug["task2_sha256"] != digest or len(aug["nets"]) != len(ext["intervals"]):
            raise ValueError("Expected two matching augmented models")
        experts = EventPredictors({**ext, "intervals": aug["nets"]}, device)
        extra = forward(cal)
        audit = {"original": validation["interval_calibrated"]}
        for name, values in (("extra", extra), ("blend", (extra + calibration) / 2)):
            audit[name] = cross_validate(values, y[cal], groups[cal], cal_phase)[
                "interval_calibrated"
            ]
        (folder / "augmentation.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        print(audit)
        return
    test_phase = phase(waves[test])
    scores = forward(test)
    target = y[test]
    v1 = np.array(base["blend"])
    baseline = expit(scores[:, :3] @ v1[:-1] + v1[-1] + base["shift"])
    retrained = np.load(folder / "refit_holdout.npy")
    if (
        metrics(target, retrained) != refit["holdout"]
        or metrics(target, native[test]) != ref["holdout"]
    ):
        raise ValueError("Reference reports do not match evaluation arrays")
    rows = {
        "previous": metrics(target, baseline),
        "public_native_replay": ref["holdout"],
        "local_architecture_refit": refit["holdout"],
    }
    summary = {
        "protocol": "same public overlap-group split as v1; reused holdout, not blind",
        "split_seed": 18457,
        "n": len(test),
        "groups": len(np.unique(groups[test])),
        "positive": int(target.sum()),
        "holdout": rows,
        "target_relative_15pct_vs_public_replay": {k: 1.15 * ref["holdout"][k] for k in KEYS},
        "calibration": {},
        "calibration_group_cv": validation,
        "calibration_public_by_alignment": {
            key: metrics(y[cal][cal_phase == code], native[cal][cal_phase == code])
            for key, code in (("early", -1), ("late", 1))
            if len(np.unique(y[cal][cal_phase == code])) == 2
        },
        "comparisons": {},
        "checkpoint_sha256": {},
    }
    # A cutoff based only on training groups defines the lower-variability slice.
    train = split(groups)[0]
    sd = x[:, names.index("level_std")]
    cutoff = float(np.median(sd[train]))
    quiet = sd[test] <= cutoff
    summary["low_variability"] = {
        "training_median_sd": cutoff,
        "n": int(quiet.sum()),
        "previous": metrics(target[quiet], baseline[quiet]),
    }
    for key, width in variants.items():
        beta, correction = fits[key]
        state = checkpoint(
            base, ext, beta, correction, ref["task3_sha256"] if key == "hybrid" else None
        )
        summary["checkpoint_sha256"][key + "_eval"] = save_checkpoint(
            folder / (key + "_eval.pt"), state
        )
        prob = apply_blend(scores[:, :width], beta, test_phase, correction)
        np.save(folder / (key + "_holdout.npy"), prob)
        rows[key] = metrics(target, prob)
        summary["low_variability"][key] = metrics(target[quiet], prob[quiet])
        summary["calibration"][key] = {
            "logit_coefficients": dict(
                zip((*state["branches"], "intercept"), beta.tolist(), strict=True)
            ),
            "correction": correction.tolist(),
            "metrics": metrics(
                y[cal], apply_blend(calibration[:, :width], beta, cal_phase, correction)
            ),
        }
        for label, control in (
            ("v1", baseline),
            ("public_replay", native[test]),
            ("local_refit", retrained),
        ):
            summary["comparisons"][key + "_vs_" + label] = compare(
                target, control, prob, groups[test]
            )
    print(json.dumps(rows, indent=2), flush=True)
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def package(folder, base_full):
    """Transfer frozen calibration settings to full-data models without holdout selection."""
    report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    base = torch.load(base_full, map_location="cpu", weights_only=True)
    extension = load_extension(folder, "full")
    for key in ("events", "hybrid"):
        frozen = torch.load(folder / (key + "_eval.pt"), map_location="cpu", weights_only=True)
        if (
            frozen["extension"]["names"] != extension["names"]
            or frozen["names"] != base["names"]
            or frozen["extension"]["task2_sha256"] != extension["task2_sha256"]
        ):
            raise ValueError("Mismatched refit models")
        state = checkpoint(
            base,
            extension,
            np.array(frozen["blend"]),
            np.array(frozen["correction"]),
            frozen["extension"].get("task3_sha256"),
        )
        filename = "task3_" + key + ".pt"
        report["checkpoint_sha256"][key + "_full"] = save_checkpoint(folder / filename, state)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/upgrade"))
    parser.add_argument("--base-eval", type=Path, default=BASE / "task3/results/evaluation.pt")
    parser.add_argument("--base-full", type=Path, default=BASE / "checkpoints/task3_multiscale.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--audit-augmentation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.package:
        package(args.output, args.base_full)
    else:
        evaluate(args.cache, args.output, args.base_eval, args.device, args.audit_augmentation)
