"""Hierarchical FHR ranking with local evidence gated by longer context."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .quiet_data import LEVEL, cutoff
from .research import Data

OUT = Path("runs/task3/rank")


def block(inputs, outputs, width=3, stride=1):
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, width, stride=stride, padding=width // 2, bias=False),
        nn.BatchNorm1d(outputs),
        nn.SiLU(),
    )


def moments(x, w, factor):
    """Aggregate a temporal scale without letting gaps dilute genuine measurements."""
    values = x.unflatten(-1, (-1, factor))
    weight = w.unflatten(-1, (-1, factor))
    mass = weight.sum(-1).clamp_min(1e-4)
    mean = (values * weight).sum(-1) / mass
    square = (values.square() * weight).sum(-1) / mass
    spread = (square - mean.square()).clamp_min(0).add(1e-4).sqrt() - 0.01
    return torch.cat([mean, spread], 1), weight.mean(-1)


class ScaleNet(nn.Module):
    """Five-second input tokens, 15 s local evidence and 1- and 5-minute context."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(block(28, 32, 5, 3), block(32, 24))
        self.minute = nn.Sequential(block(48, 32), block(32, 24))
        self.slow = block(48, 24)
        self.slow_gate = nn.Conv1d(24, 24, 1)
        self.minute_gate = nn.Conv1d(24, 24, 1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(289),
            nn.Dropout(0.25),
            nn.Linear(289, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 3),
        )

    @staticmethod
    def gate(detail, context, projection, factor):
        residual = torch.tanh(projection(context))
        return detail * (1 + residual.repeat_interleave(factor, dim=-1))

    def forward(self, x, phase):
        w = x[:, -1:]
        local = self.local(x * w)
        w15 = F.avg_pool1d(w, 3)
        pooled, w60 = moments(local, w15, 4)
        minute = self.minute(pooled)
        pooled, w300 = moments(minute, w60, 5)
        slow = self.slow(pooled)
        minute = self.gate(minute, slow, self.slow_gate, 5)
        local = self.gate(local, minute, self.minute_gate, 4)
        halves = [
            moments(values, weight, values.size(-1) // 2)[0].flatten(1)
            for values, weight in ((local, w15), (minute, w60), (slow, w300))
        ]
        stats = torch.cat([*halves, phase[:, None]], dim=1)
        common, early, late = self.head(stats).unbind(1)
        return common + early * (-phase).relu() + late * phase.relu()


def rank_loss(z, y):
    """Pairwise logistic surrogate for the probability of misordering two classes."""
    positive, negative = z[y == 1], z[y == 0]
    if not len(positive) or not len(negative):
        return z.sum() * 0
    return F.softplus(negative[:, None] - positive[None, :]).mean()


def average_shifts(tokens, radius, predict):
    """Average logits over within-window shifts, replicating each window's endpoints."""
    if radius not in (0, 1, 2, 3):
        raise ValueError("Expected a shift radius of 0 to 3 five-second tokens")
    z = predict(tokens)
    if not radius:
        return z
    index = np.arange(tokens.shape[-1])
    views = [z]
    for distance in range(1, radius + 1):
        for offset in (-distance, distance):
            source = (index + offset).clip(0, len(index) - 1)
            views.append(predict(np.take(tokens, source, axis=-1)))
    return np.mean(views, axis=0)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.radius = state.get("radius", 0)
        self.net = ScaleNet()
        self.net.load_state_dict(state["net"])
        self.net.to(device).eval()

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        a = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)

        def predict(view):
            x = torch.as_tensor(view, dtype=torch.float32, device=self.device)
            return self.net(x, a).cpu().numpy()

        return average_shifts(tokens, self.radius, predict)


def train(d, ids, control):
    torch.manual_seed(509)
    rng = np.random.default_rng(509)
    model = ScaleNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
    epochs = 11
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    for epoch in range(epochs):
        start = monotonic()
        total = 0.0
        for batch in np.array_split(rng.permutation(ids), (len(ids) + 255) // 256):
            x = torch.from_numpy(d.tokens[batch]).float()
            a = torch.from_numpy(d.phase[batch]).float()
            y = torch.from_numpy(d.y[batch]).float()
            u = torch.rand(len(batch), 1, 1)
            x[:, :11] *= u > 0.08
            x[:, 11:-1] *= u < 0.92
            z = model(x, a * (torch.rand_like(a) > 0.15))
            loss = F.binary_cross_entropy_with_logits(z, y)
            if not control:
                loss = loss + 0.5 * rank_loss(z, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        schedule.step()
        print(epoch + 1, round(total / len(ids), 5), round(monotonic() - start, 2), flush=True)
    return {"digest": d.digest, "net": model.state_dict(), "control": control}


def run(full, control):
    d = Data()
    ids = np.arange(len(d.y)) if full else d.tr
    del d.waves
    state = train(d, ids, control)
    label = "full" if full else "dev"
    suffix = "_control" if control else ""
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f"{label}_scales{suffix}.pt"
    if not full:
        model = Predictor(state)
        p = expit(
            np.concatenate(
                [
                    model.logits(None, None, d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 24)
                ]
            )
        )
        q = d.x[d.ca, LEVEL] <= cutoff(d)
        y = d.y[d.ca]
        print("Calibration", metrics(y, p), metrics(y[q], p[q]), flush=True)
    torch.save(state, path)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.full, args.control)
