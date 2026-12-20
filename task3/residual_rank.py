"""Remove unpredictable sibling evidence from cross-fitted pairwise rank residuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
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
    t = np.asarray(tokens, dtype=np.float16).astype(np.float32)
    # Describe localized evidence both by magnitude and when it occurs.
    parts = [x, trends(t)]
    for span in (6, 24):
        blocks = t.reshape(len(t), 28, -1, span).mean(-1)
        time = np.linspace(-1, 1, blocks.shape[-1], dtype=np.float32)
        diff = np.diff(blocks, axis=-1)
        parts.extend([blocks @ time / len(time), diff.min(-1), diff.max(-1)])
        depth = blocks - blocks.mean(-1, keepdims=True)
        energy = depth**2
        parts.append((energy @ time) / (energy.sum(-1) + 0.01))
    return np.column_stack(parts).astype(np.float32)


def scaling(x):
    lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0).astype(np.float32)
    return mid, np.where(hi > lo, (hi - lo) * 0.5, 1.0)


def ridge(x, y):
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += len(x) * 0.105
    return solve(gram, x.T @ y, assume_a="pos")


def basis(x, mid, scale):
    return np.column_stack(
        [transform(x, mid, scale), np.full(len(x), 3.0, dtype=np.float32)]
    )


def crossfit(raw, y, folds=5):
    """Each row represents a verified pair, ordered early then late.

    Both predictors of the innovation exclude the entire target group.
    Group labels never enter the student except through training losses.
    """
    pairs = raw.reshape(len(y), 2, -1)
    oof = np.empty((len(y), 2), np.float32)
    surprise = np.empty_like(oof)
    for val in np.array_split(np.random.default_rng(524).permutation(len(y)), folds):
        keep = np.ones(len(y), bool)
        keep[val] = False
        estimates = []
        for side in (0, 1):
            fit = pairs[keep, side]
            mid, scale = scaling(fit)
            a = basis(fit, mid, scale)
            b = basis(pairs[val, side], mid, scale)
            beta = ridge(a, 2 * y[keep] - 1)
            oof[val, side] = b @ beta
            estimates.append((a, b, a @ beta))
        for side, (a, b, _) in enumerate(estimates):
            # Subtract only evidence from the companion that the visible
            # record could not predict. Keep the predictable component.
            observed = estimates[1 - side][2]
            expected = b @ ridge(a, observed)
            surprise[val, side] = (oof[val, 1 - side] - expected) * 0.5
    return oof.ravel(), surprise.ravel()


def anchor(x, a, betas):
    left, right = (x @ betas.T).T
    return 2.5 * np.where(a < 0, left, np.where(a > 0, right, (left + right) * 0.5))


def design(x, a, offset):
    return np.column_stack([x, 0.4 * x * a[:, None], a, offset]).astype(np.float32)


def network(width):
    return nn.Sequential(
        nn.Dropout(0.31),
        nn.Linear(width, 96, bias=False),
        nn.BatchNorm1d(96),
        nn.SiLU(),
        nn.Dropout(0.4),
        nn.Linear(96, 1),
        nn.Flatten(0),
    )


def objective(delta, base, y, innovation, a, adjust):
    # The corrected labels are gradient targets, not probabilities. Do not
    # clip at zero or one, which would bias the mean of the control variate.
    target = y - adjust * innovation
    z = delta + base
    err = z.sigmoid() - target
    # Only compare windows of the same phase, ensuring distinct pairs.
    gap = base[:, None] - base[None, :]
    near = (1 / (1 + gap.square())) * (a[:, None] == a[None, :])
    near.fill_diagonal_(0)
    loss = (near * (err[:, None] - err[None, :]).square()).sum() / near.sum().clamp_min(
        1
    )
    return (
        (F.softplus(z) - target * z).mean() + 0.6 * loss + 0.012 * delta.square().mean()
    )


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.center, self.scale, self.betas = [
            state[k].numpy() for k in ("center", "scale", "betas")
        ]
        self.nets = []
        for params in state["nets"]:
            net = network(2 * len(self.center) + 2)
            net.load_state_dict(params)
            self.nets.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        x = basis(descriptors(features, tokens), self.center, self.scale)
        a = np.asarray(alignment, dtype=np.float32)
        base = anchor(x, a, self.betas)
        h = torch.as_tensor(design(x[:, :-1], a, base), device=self.device)
        return base + torch.stack([net(h) for net in self.nets]).mean(0).cpu().numpy()


def train(x, base, y, innovation, a, adjust, seed):
    torch.manual_seed(seed)
    model = network(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00015)
    for _ in range(12):
        for ids in torch.randperm(len(x)).split(256):
            loss = objective(
                model(x[ids]), base[ids], y[ids], innovation[ids], a[ids], adjust
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    print("Fitted", seed, adjust, flush=True)
    return model.eval().state_dict()


def fit(full):
    d = Data()
    ids = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr).ravel()
    del d.waves
    rows = np.array_split(ids, (len(ids) + 95) // 96)
    raw = np.vstack([descriptors(d.x[i], d.tokens[i]) for i in rows])
    y = d.y[ids].astype(np.float32)
    phase = d.phase[ids]
    print("Cross-fitting", raw.shape, flush=True)
    oof, innovation = crossfit(raw, y[::2])
    base = 2.5 * oof
    center, scale = scaling(raw)
    h = basis(raw, center, scale)
    del raw
    betas = np.stack([ridge(h[k::2], 2 * y[k::2] - 1) for k in (0, 1)])
    x = design(h[:, :-1], phase, base)
    del h
    args = (
        torch.from_numpy(x),
        torch.from_numpy(base),
        torch.from_numpy(y),
        torch.from_numpy(innovation),
        torch.from_numpy(phase),
    )
    residual = y - expit(base)
    adjust = float(
        np.clip((innovation @ residual) / (innovation @ innovation + 1e-6), 0.0, 0.8)
    )
    print("Adjustment", adjust, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, amount in (("", adjust), ("_control", 0.0)):
        state = {
            "digest": d.digest,
            "center": torch.from_numpy(center),
            "scale": torch.from_numpy(scale),
            "betas": torch.from_numpy(betas),
            "adjust": amount,
            "nets": [train(*args, amount, seed) for seed in (73, 413)],
        }
        prefix = "full" if full else "dev"
        name = "residual_rank" + suffix
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if not full:
            predictor = Predictor(state)
            z = np.concatenate(
                [
                    predictor.logits(None, d.x[i], d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 28)
                ]
            )
            q = d.x[d.ca, LEVEL] <= cutoff(d)
            labels = d.y[d.ca]
            report = {
                "all": metrics(labels, expit(z)),
                "quiet": metrics(labels[q], expit(z[q])),
                "adjustment": amount,
                "fit_oof_anchor": metrics(y, expit(base)),
                "fit_residual_mse": float(
                    np.mean((residual - amount * innovation) ** 2)
                ),
            }
            (OUT / f"{name}.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
