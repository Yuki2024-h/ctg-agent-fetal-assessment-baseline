"""Single-window 4 Hz patches and rank-aware learning for Task 3."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import N

CHANNELS = 20


def patches(wave):
    """Compress each 5 s patch to four masked 1.25 s levels and variation profiles."""
    x = np.asarray(wave, dtype=np.float32)
    if x.shape != (N,):
        raise ValueError("Expected 4800 FHR samples")
    good = np.isfinite(x) & (x >= 50) & (x <= 210)
    median = np.median(x[good]) if good.any() else 140.0
    clean = np.where(good, x, 0.0)
    valid = good.reshape(-1, 20)
    blocks = clean.reshape(-1, 20)
    count = valid.sum(1)
    level = np.where(count > 0, blocks.sum(1) / count.clip(1), median)
    residual = np.where(valid, blocks - level[:, None], 0)
    # Only adjacent valid readings contribute to the difference stream,
    # including the transition between two consecutive patches.
    adjacent = good & np.r_[False, good[:-1]]
    change = np.where(adjacent, np.diff(clean, prepend=clean[0]), 0).reshape(-1, 20)
    size = adjacent.reshape(-1, 20).sum(1).clip(1)
    magnitude = np.abs(change)
    summary = np.stack(
        [
            (level - 140) / 20,
            (level - median) / 15,
            np.arcsinh(np.sqrt(np.square(residual).mean(1)) / 3),
            np.arcsinh(np.ptp(residual, axis=1) / 8),
            np.arcsinh(change.sum(1) / 6),
            np.arcsinh(magnitude.sum(1) / size),
            np.arcsinh(magnitude.max(1) / 4),
            (magnitude > 0).sum(1) / size,
            (magnitude > 5).sum(1) / size,
            (magnitude > 10).sum(1) / size,
            np.diff(valid, axis=1).mean(1),
            count / 20,
        ]
    )
    # Pool inside each subpatch so single-sample noise cannot identify a record.
    counts = valid.reshape(-1, 4, 5).sum(-1).clip(1)
    shape = residual.reshape(-1, 4, 5).sum(-1) / counts
    activity = magnitude.reshape(-1, 4, 5).sum(-1) / counts
    return np.concatenate([np.arcsinh(shape.T / 3), np.arcsinh(activity.T), summary]).astype(
        np.float32
    )


def _conv(inputs, outputs, width, stride):
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, width, stride, padding=width // 2, bias=False),
        nn.BatchNorm1d(outputs),
        nn.SiLU(),
    )


class PatchNet(nn.Module):
    """Combine within-patch morphology with short and sustained event evidence."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            _conv(CHANNELS, 24, 5, 2),
            _conv(24, 32, 3, 1),
            _conv(32, 32, 5, 2),
        )
        self.context = _conv(32, 48, 7, 2)
        self.head = nn.Sequential(
            nn.BatchNorm1d(160),
            nn.Dropout(0.25),
            nn.Linear(160, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )

    @staticmethod
    def _pool(features, quality):
        weight = F.avg_pool1d(quality, quality.size(-1) // features.size(-1))
        supported = features * weight
        # A few sustained responses matter more than a single isolated spike.
        mean = supported.sum(-1) / weight.sum(-1).clamp_min(1)
        peak = supported.topk(3, dim=-1).values.mean(-1)
        return mean, peak

    def forward(self, tokens):
        x = tokens.float()
        quality = x[:, -1:]
        event = self.encoder(x * quality)
        context = self.context(event)
        pooled = (*self._pool(event, quality), *self._pool(context, quality))
        return self.head(torch.cat(pooled, dim=1)).squeeze(-1)


def fit_patch(waves, y, groups, *, seed, epochs=9, device="cpu"):
    """Use raw training waves. The caller must split by group before fitting."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if (
        len(waves) != len(y)
        or len(groups) != len(y)
        or np.shape(y) != (len(y),)
        or len(y) < 2
        or epochs < 1
    ):
        raise ValueError("Need aligned waves, labels and groups, >=2 rows and >=1 epoch")
    # Keep one host-side half precision cache, casting just the active batch.
    cache = np.empty((len(y), CHANNELS, 240), dtype=np.float16)
    for i, wave in enumerate(waves):
        cache[i] = patches(wave)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    model = PatchNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(y)), (len(y) + 191) // 192):
            logits = model(torch.from_numpy(cache[batch]).to(device))
            labels = target[torch.as_tensor(batch, device=device)]
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            # Smooth AUROC surrogate using each positive-negative pair once.
            positive = logits[labels == 1]
            negative = logits[labels == 0]
            if positive.numel() and negative.numel():
                loss = loss + 0.15 * F.softplus(negative[None, :] - positive[:, None]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    return model.eval()
