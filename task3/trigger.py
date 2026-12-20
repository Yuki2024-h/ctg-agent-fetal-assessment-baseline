"""Align multiple time scales on local troughs to learn onset and recovery patterns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .research import Data

OUT = Path("runs/task3/rank")


def triggered(tokens):
    """Describe shoulders around soft event anchors at 15, 45 and 105 seconds."""
    t = np.asarray(tokens, dtype=np.float16).astype(np.float32)
    support = t[:, 27]
    values = t[:, [0, 3, 4, 6, 12, 14, 16, 18, 20, 21, 22, 23, 26]]
    result = []
    for width in (3, 9, 21):

        def mean(x, w=width):
            return uniform_filter1d(x, w, axis=-1, mode="constant")

        covered = mean(support)
        smoothed = mean(values * support[:, None]) / covered[:, None].clip(0.05)
        # Temporal flanks have the same length as the central interval.
        pre, mid, post = (
            smoothed[:, :, : -2 * width],
            smoothed[:, :, width:-width],
            smoothed[:, :, 2 * width :],
        )
        usable = (
            np.minimum.reduce(
                [covered[:, : -2 * width], covered[:, width:-width], covered[:, 2 * width :]]
            )
            >= 0.65
        )
        drop = (pre[:, 0] - mid[:, 0]) * 20
        recovery = (post[:, 0] - mid[:, 0]) * 20
        score = (0.5 * (drop + recovery) + 0.5 * np.minimum(drop, recovery) - mid[:, 4] * 5).clip(
            -30, 60
        )
        # Anchor weights favor sharp, bilateral drops and use no label or hard event cutoff.
        positions = np.arange(width, 240 - width)
        for half in (positions < 120, positions >= 120):
            mask = usable & half
            weight = np.exp((score / 5).clip(-8, 9)) * mask
            weight /= weight.sum(1, keepdims=True).clip(0.001)
            for data in (mid, pre - mid, post - mid):
                result.append((data * weight[:, None]).sum(-1))
            result.append(
                np.column_stack(
                    [
                        (weight * v).sum(1)
                        for v in (
                            drop,
                            recovery,
                            abs(drop - recovery),
                            score,
                            weight,
                            positions / 240,
                        )
                    ]
                )
            )
            result.append(
                np.column_stack(
                    [
                        mask.mean(1),
                        np.where(mask, score, 0).max(1),
                        (np.maximum(score - 6, 0) * mask).mean(1),
                    ]
                )
            )
    return np.column_stack(result).astype(np.float32)


def descriptors(features, tokens, control):
    t = np.asarray(tokens, dtype=np.float16).astype(np.float32)
    h = t.reshape(len(t), 56, 120)
    x = np.column_stack([features, h.mean(2), h.std(2), h.max(2), h.min(2)])
    return x if control else np.column_stack([x, triggered(t)])


def design(x, phase, center, scale):
    z = np.arcsinh((x - center) / scale).clip(-3, 3)
    a = np.asarray(phase)[:, None]
    return np.column_stack([z, z * a * 0.4, a * 2]).astype(np.float32)


def network(n):
    return nn.Sequential(
        nn.Dropout(0.28),
        nn.Linear(n, 96),
        nn.BatchNorm1d(96),
        nn.SiLU(),
        nn.Dropout(0.4),
        nn.Linear(96, 1),
        nn.Flatten(0),
    )


class Predictor:
    def __init__(self, state, device="cpu"):
        self.control = state["control"]
        self.center = state["center"].numpy()
        self.scale = state["scale"].numpy()
        self.device = device
        self.models = []
        for params in state["nets"]:
            net = network(2 * len(self.center) + 1)
            net.load_state_dict(params)
            self.models.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        x = descriptors(features, tokens, self.control)
        values = torch.as_tensor(design(x, alignment, self.center, self.scale), device=self.device)
        return torch.stack([net(values) for net in self.models]).mean(0).cpu().numpy()


def train(full, control):
    d = Data()
    del d.waves
    idx = np.arange(len(d.y)) if full else d.tr
    x = np.vstack(
        [
            descriptors(d.x[i], d.tokens[i], control)
            for i in np.array_split(idx, (len(idx) + 95) // 96)
        ]
    )
    lo, center, hi = np.percentile(x, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, (hi - lo) / 2, 1.0)
    features = torch.from_numpy(design(x, d.phase[idx], center, scale))
    y = torch.from_numpy(d.y[idx]).float()
    del x
    print("Training", full, control, features.shape, flush=True)
    state = {
        "control": control,
        "digest": d.digest,
        "center": torch.from_numpy(center),
        "scale": torch.from_numpy(scale),
        "nets": [],
    }
    for seed in (67, 137, 311, 383):
        torch.manual_seed(seed)
        net = network(features.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00015)
        for _ in range(12):
            net.train()
            for i in torch.randperm(len(idx)).split(384):
                z = net(features[i])
                label = y[i]
                loss = F.binary_cross_entropy_with_logits(z, label)
                pos, neg = z[label == 1], z[label == 0]
                if len(pos) and len(neg):
                    loss = loss + 0.35 * F.softplus(neg[None, :] - pos[:, None]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            schedule.step()
        state["nets"].append(net.eval().state_dict())
    prefix = "full" if full else "dev"
    suffix = "_control" if control else ""
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / f"{prefix}_trigger{suffix}.pt")
    if not full:
        model = Predictor(state)
        scores = np.concatenate(
            [model.logits(None, d.x[i], d.tokens[i], d.phase[i]) for i in np.array_split(d.ca, 26)]
        )
        print("Calibration", metrics(d.y[d.ca], expit(scores)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.full, args.control)
