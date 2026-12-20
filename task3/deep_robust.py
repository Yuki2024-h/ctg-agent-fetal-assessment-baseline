"""Calibration-only selection, confidence weighting and robust targets on the joint readout."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .deep_context import build
from .deep_maps import OUT, cache
from .domain7 import center
from .evaluation import metrics
from .hard import global_design
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import RESULTS, weights, write
from .research import Data
from .train import save_checkpoint


def teachers(raw, y):
    """Paired early/late ridge teachers with whole groups left out together."""
    if len(raw) != 2 * len(y):
        raise ValueError("Expected paired views")
    z = np.empty((len(y), 2), np.float32)
    cols = np.random.default_rng(220).choice(
        raw.shape[1], min(1024, raw.shape[1]), replace=False
    )
    pair = raw[:, cols].reshape(len(y), 2, -1)
    for valid in np.array_split(np.random.default_rng(52).permutation(len(y)), 5):
        train = np.ones(len(y), bool)
        train[valid] = False
        for j in (0, 1):
            x = pair[:, j]
            u = transform(x, *center(x[train]))
            h = np.column_stack([u, np.ones(len(u), np.float32)])
            a = h[train]
            b = a.T @ a
            b.flat[:: len(b) + 1] += 0.10 * len(a)
            beta = np.linalg.solve(b, a.T @ (2 * y[train].astype(np.float32) - 1))
            z[valid, j] = h[valid] @ beta
    return expit(3 * z)


def policies(y, p):
    """Use fit-only labels and held-out predictions to estimate how surprising each view is."""
    confidence = np.where(y > 0, p.ravel(), 1 - p.ravel())
    gap = np.repeat(abs(p[:, 0] - p[:, 1]), 2)
    keep = np.ones_like(y)
    yield "direct", y, keep
    yield "discard_weak_view", y, (confidence >= 0.22).astype(float)
    yield "discount_conflict", y, np.exp(-3 * gap)
    yield "emphasize_conflict", y, 1 + 4 * gap
    yield "visibility_weight", y, 0.15 + 0.85 * confidence
    yield "marginalize", 0.5 * y + 0.5 * p.ravel(), keep
    soft = 0.6 * y + 0.4 * p[:, ::-1].ravel()
    yield "sibling_transfer", soft, keep
    early = (np.arange(len(y)) % 2) == 0
    yield "future_only", np.where(early, soft, y), keep
    yield "history_only", np.where(early, y, soft), keep
    yield "smooth_conflict", y * (1 - gap) + gap * p.ravel(), keep
    yield "stress_uncertain", y, 0.1 + 4 * confidence * (1 - confidence)


def learn(h, y, weight):
    w = weight.astype(float) / weight.sum()

    def loss(b):
        z = (h @ b.astype(np.float32)).astype(float)
        grad = (expit(z) - y) * w
        return w @ (np.logaddexp(0, z) - y * z) + 0.025 * b @ b, h.T @ grad.astype(
            np.float32
        ) + 0.05 * b

    fit = minimize(
        loss,
        np.zeros(h.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 240, "ftol": 1e-8, "maxls": 50},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def run(d):
    maps = cache(d)
    pairs = ordered_pairs(d, d.tr)
    ix = pairs.ravel()
    raw = build(d, maps, ix)
    p = teachers(raw, d.y[pairs[:, 0]])
    norms = center(raw)
    h = global_design(transform(raw, *norms), d.phase[ix])
    del raw
    v = global_design(transform(build(d, maps, d.ca), *norms), d.phase[d.ca])
    q = d.x[d.ca, LEVEL] <= cutoff(d)
    a = d.phase[d.ca]
    y = d.y[d.ca]
    report = {}
    sources = {}
    normalizers = {}
    for name, target, w in policies(d.y[ix].astype(float), p):
        beta = learn(h, target, w)
        z = v @ beta
        if name in ("direct", "sibling_transfer", "stress_uncertain"):
            sources[name] = z
            fit_scores = (h @ beta).reshape(-1, 2)
            normalizers[name] = (fit_scores.mean(0), fit_scores.std(0))
        report[name] = {
            k: metrics(y[m], expit(z[m]))["auroc"]
            for k, m in (
                ("all", np.ones(len(y), bool)),
                ("quiet", q),
                ("early", a < 0),
                ("late", a > 0),
            )
        }
        report[name]["training_support"] = int(np.count_nonzero(w))
        print(name, report[name], flush=True)
    # Transfer was useful for the early phase only. Align the two specialists
    # to the direct readout on fit rows so that cross-phase ranks remain comparable.
    score = sources["direct"].copy()
    mu, sd = normalizers["direct"]
    for j, (key, mask) in enumerate(
        (("sibling_transfer", a < 0), ("stress_uncertain", a > 0))
    ):
        center_j, scale_j = normalizers[key]
        score[mask] = (sources[key][mask] - center_j[j]) * (sd[j] / scale_j[j]) + mu[j]
    report["asymmetric"] = {
        k: metrics(y[m], expit(score[m]))["auroc"]
        for k, m in (
            ("all", np.ones(len(y), bool)),
            ("quiet", q),
            ("early", a < 0),
            ("late", a > 0),
        )
    }
    print("asymmetric", report["asymmetric"], flush=True)
    write(OUT / "robust.json", report)


def refit(d, full):
    # This target is applied only to the first view during training. Prediction
    # uses the unchanged standalone joint feature extractor.
    pairs = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr)
    ix = pairs.ravel()
    maps = cache(d)
    raw = build(d, maps, ix)
    norms = center(raw)
    p = teachers(raw, d.y[pairs[:, 0]])
    h = global_design(transform(raw, *norms), d.phase[ix])
    del raw
    _, target, w = next(
        row for row in policies(d.y[ix].astype(float), p) if row[0] == "future_only"
    )
    beta = learn(h, target, w)
    path = (
        RESULTS.parent.parent / "checkpoints/task3_joint.pt"
        if full
        else RESULTS / "joint_eval.pt"
    )
    state = weights(path)
    if state["head"]["digest"] != d.digest:
        raise ValueError("Changed inputs")
    state["head"].update(
        center=torch.from_numpy(norms[0]),
        scale=torch.from_numpy(norms[1]),
        beta=torch.from_numpy(beta),
    )
    state["training"] = "future_only"
    filename = "task3_future.pt" if full else "future_eval.pt"
    sha = save_checkpoint(OUT / filename, state)
    if full:
        write(OUT / "future_full.json", {"full": sha})
        return
    write(OUT / "future_eval.json", {"eval": sha})
    z = global_design(transform(build(d, maps, d.test), *norms), d.phase[d.test]) @ beta
    np.save(OUT / "future.npy", expit(z + state["operating_points"]["balanced"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--future", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.future:
        refit(Data(), args.full)
    else:
        run(Data())
