"""Predict the unobserved ten-minute context from a single FHR window."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .quiet_data import LEVEL, OUT, cutoff
from .research import Data


def context_targets(d, ids):
    """Only verified training pairs supply reconstruction targets, never model inputs."""
    groups = d.groups[ids]
    if not np.all(np.unique(groups, return_counts=True)[1] == 2):
        raise ValueError("Expected complete pairs of windows")
    left, right = np.argsort(groups).reshape(-1, 2).T
    a = d.phase[ids[left]]
    early, late = np.where(a < 0, left, right), np.where(a < 0, right, left)
    i, j = ids[early], ids[late]
    if not np.all((d.phase[i] == -1) & (d.phase[j] == 1) & (d.y[i] == d.y[j])):
        raise ValueError("Incompatible training pair")
    target = np.empty((len(ids), 24), np.float32)
    for start in range(0, len(i), 128):
        s = slice(start, start + 128)
        if not np.array_equal(d.waves[i[s], 2400:], d.waves[j[s], :2400]):
            raise ValueError("Pair has no exact ten-minute overlap")
        for dest, source, region in (
            (early[s], j[s], slice(120, 240)),
            (late[s], i[s], slice(0, 120)),
        ):
            # Four groups of physiology signals: levels, activity, events and support.
            x = d.tokens[source, :, region][:, [0, 1, 4, 6, 12, 13, 14, 16, 20, 21, 23, 27]].astype(
                np.float32
            )
            target[dest] = np.column_stack([x.mean(-1), x.std(-1)])
    return np.clip((target - target.mean(0)) / target.std(0).clip(0.01), -4, 4)


class ContextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(28, 32, 5, 2, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 40, 5, 2, padding=2, bias=False),
            nn.BatchNorm1d(40),
            nn.SiLU(),
            nn.Conv1d(40, 40, 3, padding=1, bias=False),
            nn.BatchNorm1d(40),
            nn.SiLU(),
        )
        self.state = nn.GRU(40, 24, batch_first=True, bidirectional=True)
        self.future = nn.Sequential(nn.Linear(50, 32), nn.SiLU(), nn.Linear(32, 24))
        self.head = nn.Sequential(
            nn.BatchNorm1d(234),
            nn.Dropout(0.25),
            nn.Linear(234, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 3),
        )

    def forward(self, x, a, q):
        h = self.encoder(x)
        w = F.avg_pool1d(x[:, -1:], 4)
        # One latent step per minute. The terminal states in each direction
        # summarize the full observed window before extrapolating its missing side.
        minute = F.avg_pool1d(h * w, 3) / F.avg_pool1d(w, 3).clamp_min(0.2)
        _, state = self.state(minute.transpose(1, 2))
        latent = torch.cat([state[0], state[1], a[:, None], q[:, None]], dim=1)
        predicted = self.future(latent)
        h = (h * w).reshape(len(x), 40, 2, 30)
        mean = h.sum(-1) / w.reshape(len(x), 1, 2, 30).sum(-1).clamp_min(1)
        peak = h.topk(3, dim=-1).values.mean(-1)
        pooled = torch.cat([mean.flatten(1), peak.flatten(1), latent, predicted], dim=1)
        common, early, late = self.head(pooled).unbind(1)
        return common + early * (-a).relu() + late * a.relu(), predicted


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.cut = state["cutoff"]
        self.models = []
        for params in state["nets"]:
            model = ContextNet()
            model.load_state_dict(params)
            self.models.append(model.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        x = torch.as_tensor(tokens, device=self.device, dtype=torch.float32)
        a = torch.as_tensor(alignment, device=self.device, dtype=torch.float32)
        q = torch.as_tensor(features[:, LEVEL] <= self.cut, device=self.device, dtype=torch.float32)
        return torch.stack([net(x, a, q)[0] for net in self.models]).mean(0).cpu().numpy()


def train(d, ids, cut, targets, aux):
    torch.manual_seed(277)
    rng = np.random.default_rng(277)
    model = ContextNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10, eta_min=0.00015)
    for epoch in range(10):
        total = 0.0
        for local in np.array_split(rng.permutation(len(ids)), (len(ids) + 255) // 256):
            idx = ids[local]
            x = torch.from_numpy(d.tokens[idx]).float()
            a = torch.from_numpy(d.phase[idx])
            q = torch.from_numpy(d.x[idx, LEVEL] <= cut).float()
            y = torch.from_numpy(d.y[idx]).float()
            a = a * (torch.rand_like(a) > 0.15)
            z, forecast = model(x, a, q)
            weight = 1 + 0.5 * q
            cls = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            pred = F.smooth_l1_loss(
                forecast, torch.from_numpy(targets[local]), reduction="none"
            ).mean(1)
            loss = ((cls + aux * pred) * weight).sum() / weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        print("latent", epoch + 1, round(total / len(ids), 5), flush=True)
    return model.state_dict()


def run(full, control):
    d = Data()
    ids = np.arange(len(d.y)) if full else d.tr
    cut = float(cutoff(d))
    targets = context_targets(d, ids)
    del d.waves
    print("Train", len(ids), cut, flush=True)
    net = train(d, ids, cut, targets, 0.0 if control else 0.35)
    state = {"nets": [net], "digest": d.digest, "cutoff": cut}
    if not full:
        model = Predictor(state)
        p = expit(
            np.concatenate(
                [
                    model.logits(None, d.x[i], d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 24)
                ]
            )
        )
        quiet = d.x[d.ca, LEVEL] <= cut
        print("Calibration", metrics(d.y[d.ca], p), metrics(d.y[d.ca][quiet], p[quiet]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "full" if full else "dev"
    suffix = "_control" if control else ""
    torch.save(state, OUT / f"{prefix}_latent{suffix}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.full, args.control)
