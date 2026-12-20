"""Compress each frozen layer separately, then learn how local evidence changes over time."""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .deep_maps import CUTS, OUT, cache, signatures
from .evaluation import metrics
from .pulse_rank import paired_loss
from .quiet_data import LEVEL, cutoff
from .research import Data


def bases(maps):
    axes = []
    for lo, hi in itertools.pairwise(CUTS):
        x = maps[:, lo:hi].transpose(0, 2, 1).reshape(-1, hi - lo).astype(np.float32)
        mu = x.mean(0)
        x -= mu
        sd = x.std(0).clip(0.02)
        x /= sd
        eig, vec = np.linalg.eigh(x.T @ x / len(x))
        proj = vec[:, -8:] / np.sqrt(eig[-8:].clip(0.05)) / sd[:, None]
        axes.append((torch.from_numpy(mu), torch.from_numpy(proj)))
    return axes


def compress(maps, axes):
    parts = []
    for lo, hi, (center, proj) in zip(CUTS[:-1], CUTS[1:], axes, strict=True):
        x = maps[:, lo:hi].transpose(0, 2, 1).astype(np.float32)
        parts.append((x - center.numpy()) @ proj.numpy())
    return (
        np.concatenate(parts, axis=2)
        .transpose(0, 2, 1)
        .clip(-6.0, 6.0)
        .astype(np.float16)
    )


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm1d(152),
            nn.Dropout1d(0.14),
            nn.Conv1d(152, 48, 1, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.path = nn.Sequential(
            nn.Conv1d(50, 48, 5, padding=2, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, dilation=3, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(289),
            nn.Dropout(0.32),
            nn.Linear(289, 48),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )

    def forward(self, x, a):
        h = self.stem(x.float())
        u = (
            torch.linspace(-1, 1, 60, device=h.device)
            .view(1, 1, -1)
            .expand(len(x), -1, -1)
        )
        z = self.path(torch.cat([h, u, a[:, None, None].expand_as(u)], 1))
        pieces = [a[:, None]]
        for v in (h, z):
            pieces.extend([v.mean(-1), v.std(-1), (v * u).mean(-1)])
        return self.head(torch.cat(pieces, 1)).flatten()


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.axes = state["axes"]
        self.nets = []
        for params in state["nets"]:
            model = Sequence()
            model.load_state_dict(params)
            self.nets.append(model.to(device).eval())

    @torch.inference_mode()
    def logits(self, maps, features, alignment):
        data = torch.as_tensor(compress(maps, self.axes), device=self.device)
        a = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)
        return (
            torch.stack([model(data, a) for model in self.nets]).mean(0).cpu().numpy()
        )


def fit(full):
    d = Data()
    ix = np.arange(len(d.y)) if full else d.tr
    del d.tokens, d.waves
    maps = cache(d)
    axes = bases(maps[np.random.default_rng(884).choice(ix, 384, replace=False)])
    x = torch.from_numpy(
        np.vstack(
            [compress(maps[i], axes) for i in np.array_split(ix, 1 + len(ix) // 96)]
        )
    )
    v = (
        None
        if full
        else torch.from_numpy(
            np.vstack([compress(maps[i], axes) for i in np.array_split(d.ca, 30)])
        )
    )
    del maps
    low = d.x[:, LEVEL] <= cutoff(d)
    a = torch.from_numpy(d.phase[ix]).float()
    y = torch.from_numpy(d.y[ix]).float()
    q = torch.from_numpy(low[ix])
    nets = []
    results = []
    for seed in (392, 648):
        torch.manual_seed(seed)
        model = Sequence()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.03)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=0.0001)
        for epoch in range(10):
            for i in torch.randperm(len(ix)).split(192):
                z = model(x[i], a[i])
                loss = F.binary_cross_entropy_with_logits(z, y[i])
                if epoch >= 3:
                    loss = loss + 0.35 * paired_loss(z, y[i], a[i], q[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
            print("latent sequence", seed, epoch + 1, flush=True)
        nets.append(model.eval().state_dict())
        if v is not None:
            with torch.inference_mode():
                a_cal = torch.from_numpy(d.phase[d.ca]).float()
                scores = torch.cat(
                    [model(v[j], a_cal[j]) for j in torch.arange(len(v)).split(128)]
                )
            results.append(scores.numpy())
            prob = expit(np.mean(results, axis=0))
            quiet = low[d.ca]
            print(
                "Calibration",
                metrics(d.y[d.ca], prob),
                metrics(d.y[d.ca][quiet], prob[quiet]),
                flush=True,
            )
    prefix = "full" if full else "dev"
    torch.save(
        {"nets": nets, "axes": axes, "digest": d.digest, "encoders": signatures()},
        OUT / f"{prefix}_sequence.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
