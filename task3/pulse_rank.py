"""Rank missing-aware native-rate waveforms before time pooling."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .hard import OUT
from .native_rate import grid
from .quiet_data import LEVEL, cutoff
from .research import Data


def signal(waves, alignment):
    """Keep all scheduled updates, including repeated observations, and exclude invalid transitions."""
    raw = np.asarray(waves, dtype=np.float32)
    a = np.asarray(alignment)
    result = np.empty((len(a), 10, 2182), np.float32)
    for code in np.unique(a):
        ids = np.flatnonzero(a == code)
        times = grid(code) if code else np.linspace(0, 4799, 2182).round().astype(int)
        x = raw[np.ix_(ids, times)]
        good = np.isfinite(x) & (x >= 50) & (x <= 210)
        value = np.where(good, x - 140, 0)
        step = np.diff(value, axis=1, prepend=value[:, :1])
        delta = np.where(good & np.roll(good, 1, axis=1), step, 0)
        band = [good, value / 20, np.arcsinh(delta / 2), np.arcsinh(np.abs(delta) / 2)]
        for width in (9, 55, 327):
            weight = uniform_filter1d(
                good.astype(np.float32), width, axis=1, mode="constant"
            )
            mean = uniform_filter1d(
                value, width, axis=1, mode="constant"
            ) / weight.clip(0.01)
            diff = (value - mean) * good
            band.extend((np.arcsinh(diff / 4), np.arcsinh(np.abs(diff) / 4)))
        result[ids] = np.stack(band, axis=1)
    return result.astype(np.float16)


def conv(n, m, k, s):
    return nn.Sequential(
        nn.Conv1d(n, m, k, s, padding=k // 2, bias=False), nn.BatchNorm1d(m), nn.SiLU()
    )


class Pulse(nn.Module):
    def __init__(self):
        super().__init__()
        self.wave = nn.Sequential(
            conv(10, 16, 9, 5), conv(16, 24, 7, 2), conv(24, 32, 7, 2)
        )
        self.aux = nn.Sequential(nn.BatchNorm1d(28), conv(28, 24, 5, 2))
        self.events = nn.Sequential(conv(58, 40, 5, 2), conv(40, 48, 5, 2))
        self.summary = conv(48, 64, 5, 2)
        self.output = nn.Sequential(
            nn.BatchNorm1d(337),
            nn.Dropout(0.32),
            nn.Linear(337, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )

    def forward(self, x, t, a):
        z = self.wave(x.float())
        events = F.interpolate(
            self.aux(t.float()), size=z.size(-1), mode="linear", align_corners=False
        )
        time = (
            torch.linspace(-1, 1, z.size(-1), device=z.device)
            .view(1, 1, -1)
            .expand(len(x), -1, -1)
        )
        phase = a[:, None, None].expand_as(time)
        h = self.events(torch.cat([z, events, time, phase], 1))
        k = self.summary(h)
        features = [a[:, None]]
        for v in (h, k):
            features.extend(
                [v.mean(-1), v.amax(-1), v[:, :, -v.shape[2] // 3 :].mean(-1)]
            )
        return self.output(torch.cat(features, 1)).flatten()


def paired_loss(z, y, a, quiet):
    """Smooth rank disagreement in a shrinking neighborhood, with BCE for severe inversions."""
    gap = z[:, None] - z[None, :]
    take = y[:, None] > y[None, :]
    same = (a[:, None] == a[None, :]) & (quiet[:, None] == quiet[None, :])
    pair = (0.5 + same.float()) * take
    err = (-gap / 0.7).sigmoid()
    return (pair * err).sum() / pair.sum().clamp_min(1)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.nets = []
        for params in state["nets"]:
            net = Pulse()
            net.load_state_dict(params)
            self.nets.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        x = torch.as_tensor(signal(waves, alignment), device=self.device)
        t = torch.as_tensor(np.asarray(tokens, dtype=np.float16), device=self.device)
        a = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)
        return torch.stack([net(x, t, a) for net in self.nets]).mean(0).cpu().numpy()


def fit(full):
    d = Data()
    ix = np.arange(len(d.y)) if full else d.tr
    OUT.mkdir(parents=True, exist_ok=True)
    x = torch.empty((len(ix), 10, 2182), dtype=torch.float16)
    for start in range(0, len(ix), 128):
        i = ix[start : start + 128]
        x[start : start + len(i)] = torch.from_numpy(signal(d.waves[i], d.phase[i]))
    print("Native input ready", len(ix), flush=True)
    y = torch.from_numpy(d.y[ix]).float()
    a = torch.from_numpy(d.phase[ix]).float()
    low = d.x[:, LEVEL] <= cutoff(d)
    q = torch.from_numpy(low[ix])
    t = torch.from_numpy(d.tokens[ix])
    states = []
    for seed in (341, 617):
        torch.manual_seed(seed)
        net = Pulse()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=0.00015)
        for epoch in range(10):
            net.train()
            for ids in torch.randperm(len(ix)).split(128):
                z = net(x[ids], t[ids], a[ids])
                loss = F.binary_cross_entropy_with_logits(z, y[ids])
                loss = loss + 0.75 * min(epoch / 4.0, 1.0) * paired_loss(
                    z, y[ids], a[ids], q[ids]
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            schedule.step()
            print("Pulse rank", seed, epoch + 1, flush=True)
        states.append(net.eval().state_dict())
        state = {"digest": d.digest, "nets": states}
        prefix = "full" if full else "dev"
        torch.save(state, OUT / f"{prefix}_pulse_rank.pt")
        if not full:
            model = Predictor(state)
            p = expit(
                np.concatenate(
                    [
                        model.logits(d.waves[i], None, d.tokens[i], d.phase[i])
                        for i in np.array_split(d.ca, 36)
                    ]
                )
            )
            truth = d.y[d.ca]
            mask = low[d.ca]
            print(
                "calibration",
                metrics(truth, p),
                metrics(truth[mask], p[mask]),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
