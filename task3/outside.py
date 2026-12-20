"""Marginalize over plausible states of the missing ten minutes at inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .latent import context_targets
from .quiet_data import LEVEL, cutoff
from .research import Data
from .trajectory import trends

OUT = Path("runs/task3/rank")
STATES = 8


def soft_states(hidden):
    """Fit a soft codebook using only verified fit-pair targets, without class labels."""
    rng = np.random.default_rng(911)
    centers = hidden[rng.choice(len(hidden), STATES, replace=False)]
    for _ in range(25):
        squared = cdist(hidden, centers, metric="sqeuclidean")
        membership = softmax(-squared / 4.0, axis=1)
        centers = (membership.T @ hidden) / membership.sum(0)[:, None].clip(1.0e-8)
    return softmax(-cdist(hidden, centers, metric="sqeuclidean") / 4.0, axis=1).astype(np.float32)


def observations(features, tokens, alignment):
    """Measure how activity changes toward the boundary facing the missing context."""
    x = np.asarray(tokens, dtype=np.float16).astype(np.float32)
    # Front windows face the right boundary. Back windows face the left.
    edge = np.where(alignment[:, None, None] > 0, x[:, :, ::-1], x)
    unknown = alignment == 0
    if unknown.any():
        edge[unknown] = (x[unknown] + x[unknown, :, ::-1]) * 0.5
    parts = [features, trends(tokens)]
    for width in (12, 36, 120):
        a, b = edge[:, :, -width:], edge[:, :, -2 * width : -width]
        parts.extend([a.mean(-1) - b.mean(-1), a.std(-1) - b.std(-1)])
    return np.column_stack(parts).astype(np.float32, copy=False)


def transform(x, center, scale):
    return np.arcsinh((x - center) / scale).clip(-3.0, 3.0).astype(np.float32, copy=False)


def marginal(gate, conditional):
    # Shared normalizer of softmax(gate) cancels in the log odds.
    pos = torch.logsumexp(gate + F.logsigmoid(conditional), 1)
    neg = torch.logsumexp(gate + F.logsigmoid(-conditional), 1)
    return pos - neg


class Mixture(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Dropout(0.28),
            nn.Linear(n, 96, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(0.36),
            nn.Linear(96, 48, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Linear(48 * 2 + 1, 2 * STATES + 1)

    def forward(self, x, a):
        h = self.encoder(x)
        common, gate, delta = self.head(torch.cat([h, 0.4 * h * a[:, None], a[:, None]], 1)).split(
            [1, STATES, STATES], 1
        )
        conditional = common + delta
        return marginal(gate, conditional), gate, conditional


def objective(output, y, target, control):
    z, gate, conditional = output
    base = F.binary_cross_entropy_with_logits(z, y)
    if control:
        return base
    log_state = F.log_softmax(gate, 1)
    risk_loss = F.binary_cross_entropy_with_logits(
        conditional, y[:, None].expand_as(conditional), reduction="none"
    )
    joint = (target * (risk_loss - 0.5 * log_state)).sum(1).mean()
    return 0.45 * base + 0.55 * joint


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.center = state["center"].numpy()
        self.scale = state["scale"].numpy()
        self.models = []
        for weights in state["nets"]:
            model = Mixture(len(self.center))
            model.load_state_dict(weights)
            self.models.append(model.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        raw = observations(features, tokens, np.asarray(alignment))
        x = torch.as_tensor(transform(raw, self.center, self.scale), device=self.device)
        a = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)
        return torch.stack([m(x, a)[0] for m in self.models]).mean(0).cpu().numpy()


def train(x, phase, y, target, seed, control):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Mixture(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00015)
    for epoch in range(12):
        for i in np.array_split(rng.permutation(len(y)), (len(y) + 383) // 384):
            a = phase[i] * (torch.rand(len(i)) > 0.1)
            loss = objective(model(x[i], a), y[i], target[i], control)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    print("Trained", seed, "control", control, flush=True)
    return model.eval().state_dict()


def fit(full):
    d = Data()
    ids = np.arange(len(d.y)) if full else d.tr
    hidden = context_targets(d, ids)
    del d.waves
    probabilities = soft_states(hidden)
    target = torch.from_numpy(probabilities)
    print("State mass", probabilities.mean(0), flush=True)
    x = np.vstack(
        [
            observations(d.x[i], d.tokens[i], d.phase[i])
            for i in np.array_split(ids, (len(ids) + 95) // 96)
        ]
    )
    lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, 0.5 * (hi - lo), 1.0).astype(np.float32)
    inputs = torch.from_numpy(transform(x, mid, scale))
    del x
    phase = torch.from_numpy(d.phase[ids]).float()
    labels = torch.from_numpy(d.y[ids]).float()
    OUT.mkdir(exist_ok=True, parents=True)
    prefix = "full" if full else "dev"
    for control in (False, True):
        state = {
            "digest": d.digest,
            "center": torch.from_numpy(mid),
            "scale": torch.from_numpy(scale),
            "nets": [
                train(inputs, phase, labels, target, seed, control) for seed in (321, 572, 804)
            ],
        }
        name = "outside_control" if control else "outside"
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if not full:
            model = Predictor(state)
            z = np.concatenate(
                [
                    model.logits(None, d.x[i], d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 32)
                ]
            )
            y = d.y[d.ca]
            q = d.x[d.ca, LEVEL] <= cutoff(d)
            print(name, metrics(y, expit(z)), metrics(y[q], expit(z[q])), flush=True)


@torch.inference_mode()
def diagnose():
    """Estimate how well the predicted gate alone ranks calibration windows."""
    d = Data()
    state = torch.load(OUT / "dev_outside.pt", map_location="cpu", weights_only=True)
    if state["digest"] != d.digest:
        raise ValueError("Development checkpoint and waveform cache differ")
    target = soft_states(context_targets(d, d.tr))
    del d.waves
    model = Predictor(state)
    gates = []
    for i in np.array_split(d.ca, 32):
        obs = observations(d.x[i], d.tokens[i], d.phase[i])
        x = torch.from_numpy(transform(obs, model.center, model.scale))
        a = torch.from_numpy(d.phase[i])
        gates.append(torch.stack([m(x, a)[1].softmax(1) for m in model.models]).mean(0).numpy())
    predicted = np.vstack(gates)
    report: dict[str, object] = {
        "calibration_mean_peak_gate_probability": float(predicted.max(1).mean())
    }
    for name, limit in (("all", np.inf), ("quiet", cutoff(d))):
        train = d.x[d.tr, LEVEL] <= limit
        valid = d.x[d.ca, LEVEL] <= limit
        weights = target[train]
        rates = weights.T @ d.y[d.tr][train] / weights.sum(0)
        # No labels enter this projection except the fit-only state averages.
        score = predicted[valid] @ rates
        report[name] = {
            "fit_soft_state_positive_rates": rates.tolist(),
            "calibration_projected_gate_auroc": metrics(d.y[d.ca][valid], score)["auroc"],
        }
    (OUT / "outside_diagnostic.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.diagnose:
        diagnose()
    else:
        fit(args.full)
