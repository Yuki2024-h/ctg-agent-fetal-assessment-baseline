"""Single-window multi-instance learning for weak, localized FHR evidence."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .quiet_data import LEVEL, OUT, cutoff
from .research import Data


def block(n, m, k, stride=1):
    return nn.Sequential(
        nn.Conv1d(n, m, k, stride, padding=k // 2, bias=False), nn.BatchNorm1d(m), nn.SiLU()
    )


class BagNet(nn.Module):
    """Forty instance centers at 30 s intervals, with separate positive and negative attention."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(block(32, 32, 5, 2), block(32, 32, 5), nn.AvgPool1d(3))
        self.context = nn.Sequential(block(32, 40, 5), block(40, 24, 3))
        self.attention = nn.Conv1d(56, 1, 1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(226),
            nn.Dropout(0.25),
            nn.Linear(226, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 3),
        )

    def forward(self, x, phase, level):
        quality = x[:, -1:]
        # Scale the shape view to each bag. Retain the original channels as well.
        raw = x[:, [1, 3, 6, 9]]
        count = quality.sum(-1, keepdim=True).clamp_min(1)
        center = (raw * quality).sum(-1, keepdim=True) / count
        spread = (((raw - center).square() * quality).sum(-1, keepdim=True) / count + 0.01).sqrt()
        normalized = ((raw - center) / spread).clamp(-5, 5) * quality
        h = self.local(torch.cat([x, normalized], dim=1))
        h = torch.cat([h, self.context(h)], dim=1)
        w = F.avg_pool1d(quality, 6)
        strength = self.attention(h).clamp(-6, 6)

        def pool(weight):
            return (h * weight).sum(-1) / weight.sum(-1).clamp_min(0.001)

        # Select both supportive and contradictory instances. Two position-specific
        # means allow one rare event to have a different effect from sustained drift.
        means = (h * w).reshape(len(h), 56, 2, 20).sum(-1)
        support = w.reshape(len(w), 1, 2, 20).sum(-1)
        stats = torch.cat(
            [
                pool(w * strength.exp()),
                pool(w * (-strength).exp()),
                (means / support.clamp_min(0.001)).flatten(1),
                phase[:, None],
                level[:, None],
            ],
            dim=1,
        )
        common, early, late = self.head(stats).unbind(1)
        return common + early * (-phase).relu() + late * phase.relu()


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.cut = state["cut"]
        self.models = []
        for params in state["nets"]:
            net = BagNet()
            net.load_state_dict(params)
            self.models.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        args = [
            torch.as_tensor(v, dtype=torch.float32, device=self.device)
            for v in (tokens, alignment, (features[:, LEVEL] / self.cut - 1).clip(-1, 3))
        ]
        return torch.stack([net(*args) for net in self.models]).mean(0).cpu().numpy()


def bag_loss(z, y, quiet):
    # Rank within quiet bags rather than globally shifting all positive predictions.
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    weight = 1 + 0.45 * quiet
    pos = z[quiet & (y == 1)]
    neg = z[quiet & (y == 0)]
    objective = (weight * bce).sum() / weight.sum()
    if len(pos) and len(neg):
        objective = objective + 0.08 * F.softplus(neg[None, :] - pos[:, None]).mean()
    return objective


def fit(full, control=False):
    d = Data()
    cut = float(cutoff(d))
    idx = np.arange(len(d.y)) if full else d.tr
    y = torch.from_numpy(d.y).float()
    level = torch.from_numpy((d.x[:, LEVEL] / cut - 1).clip(-1, 3)).float()
    phase = torch.from_numpy(d.phase).float()
    del d.waves
    state = {"cut": cut, "digest": d.digest, "nets": []}
    label = "full" if full else "dev"
    OUT.mkdir(exist_ok=True, parents=True)
    epochs = 11
    for seed in (149,):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = BagNet()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
        for epoch in range(epochs):
            for ids in np.array_split(rng.permutation(idx), (len(idx) + 255) // 256):
                x = torch.from_numpy(d.tokens[ids]).float()
                u = torch.rand(len(ids), 1, 1)
                x[:, :11] *= u > 0.075
                x[:, 11:-1] *= u < 0.925
                a = phase[ids] * (torch.rand(len(ids)) > 0.15)
                z = net(x, a, level[ids])
                loss = (
                    F.binary_cross_entropy_with_logits(z, y[ids])
                    if control
                    else bag_loss(z, y[ids], level[ids] <= 0)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            schedule.step()
            print(label, seed, epoch + 1, flush=True)
        state["nets"].append(net.eval().state_dict())
    suffix = "_control" if control else ""
    torch.save(state, OUT / f"{label}_mil{suffix}.pt")
    if not full:
        predictor = Predictor(state)
        p = expit(
            np.concatenate(
                [
                    predictor.logits(None, d.x[i], d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 24)
                ]
            )
        )
        q = d.x[d.ca, LEVEL] <= cut
        report = {"all": metrics(d.y[d.ca], p), "quiet": metrics(d.y[d.ca][q], p[q])}
        if control:
            (OUT / "mil_control.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--control",
        action="store_true",
        help="Train matched unweighted BCE instead of the quiet-window objective",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.full, args.control)
