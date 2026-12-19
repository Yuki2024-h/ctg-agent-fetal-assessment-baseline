"""Separate local evidence from pooled context using only the current FHR at inference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class EvidenceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensors = nn.Sequential(
            nn.Conv1d(28, 24, 3, padding=1, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.AvgPool1d(2),
        )
        self.context = nn.Sequential(
            nn.Conv1d(32, 40, 5, padding=2, bias=False),
            nn.BatchNorm1d(40),
            nn.SiLU(),
            nn.Conv1d(40, 32, 5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.evidence = nn.Conv1d(64, 1, 1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(128),
            nn.Dropout(0.25),
            nn.Linear(128, 32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def encode(self, x):
        quality = x[:, -1:]
        local = self.sensors(x)
        h = torch.cat([local, self.context(local)], 1)
        # Keep separate pools for stable context and local observations with
        # strong learned evidence. Fully missing patches have zero weight.
        support = F.avg_pool1d(quality, 4)
        evidence = self.evidence(h).clamp(-6, 6)
        w = support * evidence.exp()
        return h, w, support

    def forward(self, x):
        h, w, support = self.encode(x)
        focal = (h * w).sum(-1) / w.sum(-1).clamp_min(0.001)
        context = (h * support).sum(-1) / support.sum(-1).clamp_min(1)
        return self.head(torch.cat([focal, context], dim=1)).squeeze(1)


class IntervalNet(EvidenceNet):
    """Learn how context changes the relevance of the first and last ten minutes."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.BatchNorm1d(257),
            nn.Dropout(0.2),
            nn.Linear(257, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 3),
        )

    def forward(self, x, phase=None):
        if phase is None:
            phase = x.new_zeros(len(x))
        h, w, support = self.encode(x)

        def halves(weight):
            v = (h * weight).unflatten(-1, (2, -1)).sum(-1)
            count = weight.unflatten(-1, (2, -1)).sum(-1).clamp_min(0.001)
            return (v / count).flatten(1)

        stats = torch.cat([halves(w), halves(support), phase[:, None]], dim=1)
        shared, early, late = self.head(stats).unbind(1)
        return shared + early * (-phase).relu() + late * phase.relu()


def fit_evidence(
    tokens, labels, groups, seed, epochs=10, device="cpu", phase=None, transition=None
):
    """Both windows supervise a single-record classifier and a training-only pair loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = (EvidenceNet() if phase is None else IntervalNet()).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    data = torch.from_numpy(tokens)
    target = torch.as_tensor(labels, dtype=torch.float32, device=device)
    unique, idx = np.unique(groups, return_inverse=True)
    for _ in range(epochs):
        order = np.argsort(rng.permutation(len(unique))[idx.reshape(-1)], kind="stable")
        for batch in np.array_split(order, (len(order) + 255) // 256):
            x = data[torch.as_tensor(batch)].to(device=device, dtype=torch.float32)
            y = target[torch.as_tensor(batch, device=device)]
            # Force reliance on complementary features by hiding one of
            # the two local views for a small fraction of examples.
            u = torch.rand((len(batch), 1, 1), device=device)
            x[:, :11] *= u > 0.1
            x[:, 11:-1] *= u < 0.9
            if phase is None:
                z = net(x)
            else:
                alignment = torch.as_tensor(phase[batch], device=device)
                # Keep a trained fallback for unknown acquisition patterns.
                observed = alignment * (torch.rand_like(alignment) > 0.2)
                z = net(x, observed)
                if transition is not None:
                    z = transition(z, observed)
            bce = F.binary_cross_entropy_with_logits(z, y)
            linked = torch.as_tensor(np.diff(groups[batch]) == 0, device=device) & (y[1:] == y[:-1])
            pair_score = torch.logaddexp(z[1:], z[:-1]) - np.log(2)
            pair = F.binary_cross_entropy_with_logits(pair_score, y[1:], reduction="none")
            loss = bce + 0.25 * (linked * pair).sum() / linked.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    return net.eval()
