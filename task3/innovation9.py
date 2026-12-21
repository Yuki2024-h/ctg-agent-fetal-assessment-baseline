"""Forecast the partner out of fold, then remove only its unexpected risk during training."""

from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from torch.nn import functional as F

from .conditional9 import basis, design
from .deep_oof import folds
from .fusion import risk_logit
from .label_process import ordered_pairs
from .latent9 import evaluate, final_model, prepare, train_epochs
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger


def innovation(d, pair, public):
    """All instruments and all labels are from fit groups. Self scores are visible."""
    tr = pair.ravel()
    actual = expit(public[pair[:, ::-1]].ravel())
    x = design(basis(d)[tr], d.phase[tr], public[tr], 0.45)
    x = np.column_stack([x, np.ones(len(x), np.float32)])
    residual = np.zeros(len(d.y), np.float32)
    for t, v in folds(d.groups[tr]):
        h = x[t]
        w = cho_solve(
            cho_factor((h.T @ h).astype(float) + 0.12 * np.eye(h.shape[1])),
            h.T @ actual[t],
        )
        residual[tr[v]] = actual[v] - (x[v] @ w).clip(0, 1)
    return residual


def loss_fn(score, phase, labels, noise, kind):
    # Correct the score equation. No sigmoid clipping of the control variate.
    weight = 1 - 0.25 * phase
    if kind == "offset":
        adjusted = score + (2.3 - 1.2 * phase) * noise
        value = F.binary_cross_entropy_with_logits(adjusted, labels, reduction="none")
    else:
        factor = {
            "direct": 0.0,
            "weak": 0.45,
            "strong": 0.85,
            "asymmetric": 0.55 - 0.4 * phase,
        }[kind]
        value = (
            F.binary_cross_entropy_with_logits(score, labels, reduction="none")
            + factor * score * noise
        )
    return (weight * value).mean()


def run(d):
    torch.set_num_threads(2)
    pair = ordered_pairs(d, d.tr)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    noise = innovation(d, pair, public)
    x = torch.from_numpy(prepare(d))
    a, y, b, u = [
        torch.as_tensor(v, dtype=torch.float32) for v in (d.phase, d.y, public, noise)
    ]
    idx = np.r_[d.ca, d.test]
    choices = {}
    values = {}
    for kind in ("direct", "weak", "strong", "asymmetric", "offset"):
        repeated = []
        for seed in (17, 741, 1287):

            def objective(score, j, kind=kind):
                return loss_fn(score, a[j], y[j], u[j], kind)

            model = final_model(
                train_epochs(x, a, y, b, pair, seed, objective=objective)
            )
            repeated.append(evaluate(model, x, a, b, idx))
        z = np.mean(repeated, axis=0)
        choices[kind] = ledger(d, d.ca, z[: len(d.ca)])
        values[kind] = z
        print(kind, choices[kind], flush=True)
    choice = max(
        (k for k in choices if k != "direct"),
        key=lambda k: choices[k]["early"] + choices[k]["all"],
    )
    result = {"choice": choice, "calibration": choices, "holdout": {}}
    write(OUT / "innovation.json", result)
    out = {}
    for k in ("direct", choice):
        cal, test = np.split(values[k], [len(d.ca)])
        result["holdout"][k] = ledger(d, d.test, test)
        out[k + "_cal"] = cal
        out[k + "_test"] = test
    print(result["holdout"], flush=True)
    write(OUT / "innovation.json", result)
    np.savez(
        OUT / "innovation.npz",
        **out,
        cal_indices=d.ca,
        test_indices=d.test,
        digest=d.digest,
    )


if __name__ == "__main__":
    run(Data())
