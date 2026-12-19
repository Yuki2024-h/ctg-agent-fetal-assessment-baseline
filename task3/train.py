"""Select the blend on calibration groups, evaluate once and optionally refit."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.special import expit

from .ensemble import BRANCHES, Ensemble, risk_probability
from .evaluation import decision_shift, fit_blend, intervals, metrics, split
from .patch import fit_patch
from .temporal import fit_temporal
from .trees import fit_trees

SEEDS = (41, 73)


def fit_models(x, tokens, waves, y, groups, indices, device):
    models = {name: [] for name in BRANCHES}
    labels, group = y[indices], groups[indices]
    for seed in SEEDS:
        print(f"Fitting {len(labels)} rows, seed {seed}", flush=True)
        trees = fit_trees(x[indices], labels, seed=seed)
        models["trees"].append({k: torch.from_numpy(v) for k, v in trees.items()})
        net = fit_temporal(tokens[indices], labels, group, seed=seed, device=device)
        models["temporal"].append(net.cpu().state_dict())
        patch = fit_patch(waves[indices], labels, group, seed=seed, device=device)
        models["patch"].append(patch.cpu().state_dict())
    return models


def evaluate(models, x, tokens, waves, y, groups, train, cal, holdout, device, coverage):
    ensemble = Ensemble(models, device)

    def infer(indices):
        return np.concatenate(
            [
                ensemble.logits(x[b], tokens[b], waves[b])
                for b in np.array_split(indices, (len(indices) + 127) // 128)
            ]
        )

    calibration = infer(cal)
    beta = fit_blend(calibration, y[cal])
    shift = decision_shift(calibration @ beta[:-1] + beta[-1], y[cal])
    no_patch = fit_blend(calibration[:, :2], y[cal])
    two_shift = decision_shift(calibration[:, :2] @ no_patch[:-1] + no_patch[-1], y[cal])
    test = infer(holdout)
    target = y[holdout]
    logits = test @ beta[:-1] + beta[-1]
    prediction = risk_probability(logits + shift, coverage[holdout], y[train].mean())
    branches = {k: metrics(target, expit(test[:, i])) for i, k in enumerate(BRANCHES)}
    # A matched single-seed ablation. The released Task 3 weights were trained
    # on challenge data and are not a clean control on this internal split.
    control = fit_temporal(
        tokens[train], y[train], groups[train], seed=SEEDS[0], paired=False, device=device
    )
    with torch.inference_mode():

        def score(net):
            return (
                torch.cat(
                    [
                        net(torch.from_numpy(tokens[b]).to(device))
                        for b in np.array_split(holdout, 32)
                        if len(b)
                    ]
                )
                .cpu()
                .numpy()
            )

        scores = score(control)
        paired = score(ensemble.temporal[0])
    report = {
        "control_single_unpaired_temporal": metrics(target, expit(scores)),
        "single_paired_temporal": metrics(target, expit(paired)),
        "combined_without_patch": metrics(
            target, expit(test[:, :2] @ no_patch[:-1] + no_patch[-1] + two_shift)
        ),
        "branches_two_seeds": branches,
        "combined_without_offset": metrics(target, expit(logits)),
        "combined": metrics(target, prediction),
        "group_bootstrap_95pct_500": intervals(target, prediction, groups[holdout]),
        "calibration_auroc": {
            k: metrics(y[cal], expit(calibration[:, i]))["auroc"] for i, k in enumerate(BRANCHES)
        },
    }
    return beta.tolist(), shift, report


def save_checkpoint(target, state):
    torch.save(state, target)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def load_waves(cache, digest):
    raw = np.load(cache.with_suffix(".waves.npy"), mmap_mode="r", allow_pickle=False)
    if hashlib.sha256(raw.data).hexdigest() != digest:
        raise ValueError("Waveforms do not match the feature cache. Re-run task3.prepare")
    return raw


def train(cache, output, device="cpu", refit=True):
    output.mkdir(parents=True, exist_ok=True)
    with np.load(cache, allow_pickle=False) as arrays:
        x, t, y, groups = (arrays[k] for k in ("X", "tokens", "y", "groups"))
        names = arrays["names"].tolist()
        segmented = bool(arrays["segmented"])
        digest = str(arrays["manifest_sha256"])
        raw = load_waves(cache, str(arrays["wave_sha256"]))
    if (
        len(raw) != len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(t).all()
        or set(np.unique(y)) != {0, 1}
    ):
        raise ValueError("Invalid feature cache. Re-run task3.prepare")
    tr, cal, test = split(groups)
    splits = {"fit": tr, "calibration": cal, "holdout": test}
    if any(len(np.unique(y[rows])) != 2 for rows in splits.values()):
        raise ValueError("Each group split must have both classes")
    models = fit_models(x, t, raw, y, groups, tr, device)
    blend, shift, scores = evaluate(
        models, x, t, raw, y, groups, tr, cal, test, device, x[:, names.index("coverage")]
    )
    state = {
        "format": 1,
        "branches": BRANCHES,
        "models": models,
        "names": names,
        "segmented": segmented,
        "blend": blend,
        "shift": shift,
        "prior": float(y[tr].mean()),
    }
    report = {
        "protocol": "internal overlap-grouped holdout, not Codabench",
        "manifest_sha256": digest,
        "training_rows": len(y),
        "features": len(names),
        "uses_task2": segmented,
        "split_seed": 18457,
        "model_seeds": SEEDS,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": str(torch.__version__),
            "device": device,
            "threads": torch.get_num_threads(),
        },
        "partitions": {
            k: {"rows": len(b), "groups": len(np.unique(groups[b])), "positives": int(y[b].sum())}
            for k, b in splits.items()
        },
        "blend": dict(zip((*BRANCHES, "intercept"), blend)),
        "log_odds_shift": shift,
        "holdout": scores,
        "evaluation_checkpoint_sha256": save_checkpoint(output / "evaluation.pt", state),
    }
    report_path = output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Held-out metrics", scores["combined"], flush=True)
    if refit:
        state["models"] = fit_models(x, t, raw, y, groups, np.arange(len(y)), device)
        state["prior"] = float(y.mean())
        path = output / "task3_multiscale.pt"
        report["full_refit_checkpoint_sha256"] = save_checkpoint(path, state)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("All-data model", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/fit"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-refit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train(args.cache, args.output, args.device, not args.no_refit)
