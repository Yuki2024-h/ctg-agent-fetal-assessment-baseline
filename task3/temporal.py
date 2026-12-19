"""Learn event morphology at multiple scales from a single 20-minute FHR."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _block(inputs, outputs, width):
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, width, stride=2, padding=width // 2, bias=False),
        nn.BatchNorm1d(outputs),
        nn.SiLU(),
    )


class TemporalNet(nn.Module):
    """Pool persistent and focal events separately, discounting interpolated gaps."""

    def __init__(self):
        super().__init__()
        self.local = _block(11, 16, 5)
        self.event = _block(16, 24, 5)
        self.context = _block(24, 32, 7)
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * (24 + 32)),
            nn.Dropout(0.2),
            nn.Linear(112, 32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _pool(x, coverage):
        weight = F.avg_pool1d(coverage, coverage.size(-1) // x.size(-1))
        weighted = x * weight
        mean = weighted.sum(-1) / weight.sum(-1).clamp_min(1)
        return mean, weighted.amax(-1)

    def forward(self, tokens):
        quality = tokens[:, 10:11]
        masked = torch.cat([tokens[:, :10] * quality, quality], dim=1)
        event = self.event(self.local(masked))
        context = self.context(event)
        pooled = (*self._pool(event, quality), *self._pool(context, quality))
        return self.head(torch.cat(pooled, dim=1)).squeeze(-1)


def fit_temporal(tokens, y, groups, *, seed, epochs=12, device="cpu", paired=True):
    """Fit on the training partition only. Group identity is never a model input."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(tokens, dtype=torch.float32, device=device)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    if (
        x.shape != (len(y), 11, 240)
        or target.shape != (len(y),)
        or len(groups) != len(y)
        or len(y) < 2
        or epochs < 1
    ):
        raise ValueError("Need aligned tokens, labels and groups, >=2 rows and >=1 epoch")
    model = TemporalNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    unique, indices = np.unique(groups, return_inverse=True)
    indices = indices.reshape(-1)
    for _ in range(epochs):
        # Keep overlapping windows adjacent. The BCE still supervises every
        # window individually, even when a pair straddles a batch boundary.
        order = (
            np.argsort(rng.permutation(len(unique))[indices], kind="stable")
            if paired
            else rng.permutation(len(y))
        )
        for batch in np.array_split(order, (len(order) + 255) // 256):
            idx = torch.as_tensor(batch, device=device)
            logits = model(x[idx])
            labels = target[idx]
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            if paired:
                same = torch.as_tensor(np.diff(indices[batch]) == 0, device=device)
                agree = same & (labels[1:] == labels[:-1])
                # Avoid over-penalizing a large logit difference in two
                # already-confident predictions of the same outcome.
                distance = logits.sigmoid().diff().square()
                loss = loss + 0.25 * (distance * agree).sum() / agree.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    return model.eval()
