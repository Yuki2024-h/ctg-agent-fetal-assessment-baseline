"""Curriculum ranking with matched negatives and cross-fitted group confidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import Data
from .trajectory import trends

OUT = Path("runs/task3/chase")


def descriptors(x, tokens):
    # Capture persistent evidence and fluctuations within minutes separately.
    t = np.asarray(tokens, dtype=np.float16).astype(np.float32)
    minute = t.reshape(len(t), -1, 10, 12)
    level = minute.mean(-1)
    activity = minute.std(-1)
    return np.column_stack(
        [
            x,
            trends(t),
            level.std(-1),
            activity.mean(-1),
            activity.max(-1),
            level.max(-1) - level.min(-1),
        ]
    ).astype(np.float32)


def trust(x, y, groups):
    """Compute each pair's confidence using only labels from other folds."""
    if (
        len(x) % 2
        or not np.array_equal(groups[::2], groups[1::2])
        or len(np.unique(groups)) * 2 != len(x)
    ):
        raise ValueError("Groups must be contiguous verified pairs")
    if not np.array_equal(y[::2], y[1::2]):
        raise ValueError("Unmatched labels")
    # A compact fixed projection avoids an expensive covariance over all descriptors.
    rng = np.random.default_rng(163)
    subset = rng.choice(x.shape[1], min(192, x.shape[1]), replace=False)
    left, right = x[::2, subset], x[1::2, subset]
    pair = np.column_stack([left, right, np.ones(len(left))])
    score = np.zeros(len(left))
    for valid in np.array_split(rng.permutation(len(left)), 4):
        train = np.ones(len(left), bool)
        train[valid] = False
        h = pair[train]
        coef = np.linalg.solve(
            h.T @ h + np.eye(h.shape[1]) * len(h) * 0.07, h.T @ (2 * y[::2][train] - 1)
        )
        score[valid] = pair[valid] @ coef
    # Downweight cases whose hidden half gives contradictory evidence without
    # ever dropping a supervised training observation.
    confidence = 0.15 + 0.85 * expit((2 * y[::2] - 1) * score * 4)
    return torch.from_numpy(np.repeat(confidence, 2).astype(np.float32))


def match_cost(x, phase, quiet):
    """Measure support, variability and waveform similarity without using group identity."""
    signal = x[:, [0, 4, 5, 6, 7, 8, 9, 10, 11, 12]]
    delta = signal[:, None] - signal[None, :]
    cost = delta.square().mean(2)
    eligible = (phase[:, None] == phase[None, :]) & (quiet[:, None] == quiet[None, :])
    return cost.masked_fill(~eligible, torch.inf)


def ranking(z, y, cost, confidence):
    """Mine neighbors within a batch using detached logits and bounded difficulty."""
    pos, neg = z[y == 1], z[y == 0]
    if not len(pos) or not len(neg):
        return z.sum() * 0
    distance = cost[y == 1][:, y == 0]
    gap = pos[:, None] - neg[None, :]
    # Select confusable near-boundary matches rather than extreme outliers.
    ambiguity = (gap.detach().abs() / 2).square()
    weights = confidence[y == 1, None] * confidence[y == 0][None, :]
    priority = distance + ambiguity - 0.35 * weights
    k = min(5, len(neg))
    vals, ids = priority.topk(k, largest=False)
    valid = vals.isfinite()
    weight = weights.gather(1, ids) * valid
    return (F.softplus(-gap.gather(1, ids)) * weight).sum() / weight.sum().clamp_min(1)


def mine(z, y, phase, q, rng, band):
    """Mix uniform, same-stratum and near-margin comparisons in both directions."""
    positive, negative = [np.flatnonzero(y == v) for v in (1, 0)]
    p = [rng.choice(positive, 4 * len(y))]
    n = [rng.choice(negative, 4 * len(y))]
    for a in np.unique(phase):
        for quiet in (False, True):
            eligible = (phase == a) & (q == quiet)
            pos = positive[eligible[positive]]
            neg = negative[eligible[negative]]
            if not len(pos) or not len(neg):
                continue
            count = len(pos) + len(neg)
            p.append(rng.choice(pos, count))
            n.append(rng.choice(neg, count))
            for anchor, other, source, target in ((pos, neg, p, n), (neg, pos, n, p)):
                order = other[np.argsort(z[other])]
                query = np.repeat(anchor, 4)
                loc = np.searchsorted(z[order], z[query])
                span = max(1, round(len(other) * band))
                start = (loc - span).clip(0, max(0, len(other) - 2 * span))
                neighbor = start + rng.integers(
                    0, min(2 * span, len(other)), size=len(query)
                )
                source.append(query)
                target.append(order[neighbor])
    return np.concatenate(p), np.concatenate(n)


def global_design(x, a):
    return np.column_stack([x, 0.32 * x * a[:, None], a, np.ones_like(a)]).astype(
        np.float32
    )


def global_fit(x, y, a, q):
    """Iteratively narrow the mining band with a proximal constraint on drift."""
    rng = np.random.default_rng(714)
    design = global_design(x, a)
    beta: np.ndarray = np.zeros(design.shape[1])
    for band in (0.0, 0.20, 0.05):
        prior = beta.copy()
        p, n = mine(design @ prior.astype(np.float32), y, a, q, rng, band)
        weight = 0.50 if band else 0.0

        def objective(
            b: np.ndarray,
            ref: np.ndarray = prior,
            alpha: float = weight,
            pos: np.ndarray = p,
            neg: np.ndarray = n,
            matrix: np.ndarray = design,
        ) -> tuple[float, np.ndarray]:
            z = (matrix @ b.astype(matrix.dtype)).astype(float)
            value = (1 - alpha) * np.mean(np.logaddexp(0, z) - y * z)
            grad = (1 - alpha) * (expit(z) - y) / len(y)
            if alpha:
                gap = z[pos] - z[neg]
                value += alpha * np.mean(np.logaddexp(0, -gap))
                delta = alpha * expit(-gap) / len(pos)
                grad += np.bincount(neg, delta, minlength=len(y)) - np.bincount(
                    pos, delta, minlength=len(y)
                )
            residual = b - ref
            penalty = 0.012 * (b @ b) + 0.055 * alpha * (residual @ residual)
            derivative = (
                (matrix.T @ grad.astype(matrix.dtype)).astype(float)
                + 0.024 * b
                + 0.11 * alpha * residual
            )
            return float(value + penalty), derivative

        fit = minimize(
            objective,
            beta,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 130, "ftol": 1e-8},
        )
        if not fit.success:
            # Mixed-precision line searches can stall near a stationary point.
            precise = design.astype(np.float64)
            fit = minimize(
                lambda b, matrix=precise: objective(b, matrix=matrix),
                fit.x,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 130},
            )
            del precise
        if not fit.success:
            raise RuntimeError(fit.message)
        beta = fit.x
        print(
            "Global margin band",
            band,
            "pairs",
            len(p),
            "iterations",
            fit.nit,
            flush=True,
        )
    return beta.astype(np.float32)


class Ranker(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(n, 96, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(0.35),
        )
        self.head = nn.Linear(96, 2)

    def forward(self, x, a):
        base, slope = self.head(self.encoder(x)).unbind(1)
        return base + 0.4 * slope * a


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.center = state["center"].numpy()
        self.scale = state["scale"].numpy()
        self.beta = state["beta"].numpy() if "beta" in state else None
        self.models = []
        for params in state.get("nets", []):
            net = Ranker(len(self.center))
            net.load_state_dict(params)
            self.models.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        raw = descriptors(features, tokens)
        if self.beta is not None:
            x = transform(raw, self.center, self.scale)
            return global_design(x, np.asarray(alignment)) @ self.beta
        x = torch.as_tensor(transform(raw, self.center, self.scale), device=self.device)
        a = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)
        return torch.stack([net(x, a) for net in self.models]).mean(0).cpu().numpy()


def train(x, y, a, q, confidence, seed, control):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Ranker(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.0001)
    for epoch in range(12):
        for i in np.array_split(rng.permutation(len(y)), (len(y) + 255) // 256):
            inp = x[i]
            z = net(inp, a[i] * (torch.rand(len(i)) > 0.1))
            loss = F.binary_cross_entropy_with_logits(z, y[i])
            if epoch >= 3 and not control:
                cost = match_cost(inp, a[i], q[i])
                loss = loss + 0.24 * min(1.0, (epoch - 2) / 4) * ranking(
                    z, y[i], cost, confidence[i]
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
    print("Trained", seed, "control", control, flush=True)
    return net.eval().state_dict()


def fit(full, global_rank=False):
    d = Data()
    ix = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr).ravel()
    del d.waves
    x = np.vstack(
        [
            descriptors(d.x[i], d.tokens[i])
            for i in np.array_split(ix, (len(ix) + 95) // 96)
        ]
    )
    del d.tokens
    lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, 0.5 * (hi - lo), 1.0).astype(np.float32)
    x = transform(x, mid, scale)
    strength = None if global_rank else trust(x, d.y[ix], d.groups[ix])
    inputs = torch.from_numpy(x)
    y = torch.from_numpy(d.y[ix]).float()
    phase = torch.from_numpy(d.phase[ix]).float()
    cut = cutoff(d)
    quiet = torch.from_numpy(d.x[ix, LEVEL] <= cut)
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "full" if full else "dev"
    for control in (False,) if global_rank else (False, True):
        state = {
            "digest": d.digest,
            "center": torch.from_numpy(mid),
            "scale": torch.from_numpy(scale),
            "control": control,
        }
        if global_rank:
            state["beta"] = torch.from_numpy(
                global_fit(x, d.y[ix], d.phase[ix], quiet.numpy())
            )
            name = "hard_global"
        else:
            state["nets"] = [
                train(inputs, y, phase, quiet, strength, s, control)
                for s in (143, 311, 997)
            ]
            name = "hard_control" if control else "hard"
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if not full:
            predictor = Predictor(state)
            tokens = np.load("runs/task3/research/tokens.npy", mmap_mode="r")
            p = expit(
                np.concatenate(
                    [
                        predictor.logits(None, d.x[i], tokens[i], d.phase[i])
                        for i in np.array_split(d.ca, 32)
                    ]
                )
            )
            ca = d.y[d.ca]
            q = d.x[d.ca, LEVEL] <= cut
            print(name, metrics(ca, p), metrics(ca[q], p[q]), flush=True)
            del tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--global-rank", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.full, args.global_rank)
