"""Learn short-term dynamics on the observed 5/11 update grid of each record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .cadence import phase
from .evaluation import metrics
from .quiet_data import LEVEL, cutoff
from .research import Data

OUT = Path("runs/task3/chase")
CHANNELS = 14


def grid(offset):
    """Include scheduled updates even when the measured value stays unchanged."""
    if not offset:
        return np.arange(4800)
    return np.flatnonzero(
        np.isin(np.arange(4800) % 11, [0, 2, 4, 6, 8 if offset < 0 else 9])
    )


def native_tokens(waves):
    """Pool update-level motion into aligned five-second patches without spanning gaps."""
    x = np.asarray(waves, dtype=np.float32)
    a = phase(x)
    result = np.empty((len(x), CHANNELS, 240), np.float32)
    for code in np.unique(a):
        ids = np.flatnonzero(a == code)
        index = grid(code)
        values = x[np.ix_(ids, index)]
        good = np.isfinite(values) & (values >= 50) & (values <= 210)
        clean = np.where(good, values, 140.0)
        rr = 60000 / clean
        prior = np.roll(good, 1, 1)
        prior[:, 0] = False
        adj = good & prior
        step = np.where(adj, rr - np.roll(rr, 1, 1), 0.0) / 10
        prev_step = np.roll(step, 1, 1)
        valid3 = adj & np.roll(adj, 1, 1)
        turn = step * prev_step < 0
        width = 61 if code else 133
        mass = uniform_filter1d(good.astype(np.float32), width, axis=1)
        avg = uniform_filter1d(clean * good, width, axis=1) / mass.clip(0.1)
        delta = (clean - avg) / 8 * (mass > 0.7)
        starts = np.searchsorted(index, np.arange(0, 4800, 20))

        def total(v, boundaries=starts):
            return np.add.reduceat(v, boundaries, axis=1, dtype=np.float32)

        n = total(adj).clip(1)
        m = total(valid3).clip(1)
        count = total(good).clip(1)
        result[ids] = np.stack(
            [
                total(good) / np.diff(np.r_[starts, len(index)]),
                total((step == 0) & adj) / n,
                total(abs(step)) / n,
                total(step.clip(-3, 3)) / n,
                total(np.maximum(step - 1, 0)) / n,
                total(np.maximum(-step - 1, 0)) / n,
                total(turn & valid3) / m,
                total((step * prev_step > 0) & valid3) / m,
                total(abs(step - prev_step) * valid3) / m,
                total(abs(step + prev_step) * valid3) / m,
                total(delta * good) / count,
                total(abs(delta) * good) / count,
                total((step * delta).clip(-6, 6)) / n,
                total((abs(step) > 3) & adj) / n,
            ],
            axis=1,
        )
    return result.clip(-6, 6).astype(np.float16)


class UpdateNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.BatchNorm1d(28 + CHANNELS),
            nn.Conv1d(28 + CHANNELS, 32, 5, 2, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(32, 40, 5, padding=2, bias=False),
            nn.BatchNorm1d(40),
            nn.SiLU(),
        )
        self.focus = nn.Conv1d(40, 1, 1)
        self.tabular = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(339, 48), nn.BatchNorm1d(48), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(289),
            nn.Dropout(0.25),
            nn.Linear(289, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 3),
        )

    def forward(self, t, x, a):
        w = F.avg_pool1d(t[:, 27:28], 4).unflatten(-1, (2, 30))
        h = self.encoder(t)
        att = w * self.focus(h).clamp(-5, 5).exp().unflatten(-1, (2, 30))
        parts = h.unflatten(-1, (2, 30))

        def pool(weight):
            return ((parts * weight).sum(-1) / weight.sum(-1).clamp_min(0.001)).flatten(
                1
            )

        peak = (parts * w).topk(3, dim=-1).values.mean(-1).flatten(1)
        desc = torch.cat([pool(w), pool(att), peak, self.tabular(x), a[:, None]], 1)
        base, left, right = self.head(desc).unbind(1)
        return base + left * (-a).relu() + right * a.relu()


def normalize(x, center, scale):
    return np.arcsinh((x - center) / scale).clip(-3, 3).astype(np.float32)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.control = state["control"]
        self.center = state["center"].numpy()
        self.scale = state["scale"].numpy()
        self.net = UpdateNet()
        self.net.load_state_dict(state["net"])
        self.net.to(device).eval()

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        native = (
            np.zeros((len(tokens), CHANNELS, 240), np.float16)
            if self.control
            else native_tokens(waves)
        )
        x = normalize(features, self.center, self.scale)
        seq = np.concatenate([np.asarray(tokens, dtype=np.float16), native], 1)
        args = [
            torch.as_tensor(v, dtype=torch.float32, device=self.device)
            for v in (seq, x, alignment)
        ]
        return self.net(*args).cpu().numpy()


def train(full, control):
    start = monotonic()
    d = Data()
    idx = np.arange(len(d.y)) if full else d.tr
    prefix = "full" if full else "dev"
    OUT.mkdir(exist_ok=True, parents=True)
    native = None
    if not control:
        native = np.lib.format.open_memmap(
            OUT / f"{prefix}_native_rate.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(idx), CHANNELS, 240),
        )
        for i in np.array_split(np.arange(len(idx)), (len(idx) + 95) // 96):
            native[i] = native_tokens(d.waves[idx[i]])
        native.flush()
    del d.waves
    lo, center, hi = np.percentile(d.x[idx], [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, (hi - lo) / 2, 1.0)
    obs = torch.from_numpy(normalize(d.x[idx], center, scale))
    phase_tensor = torch.from_numpy(d.phase[idx]).float()
    labels = torch.from_numpy(d.y[idx]).float()
    torch.manual_seed(179)
    rng = np.random.default_rng(179)
    model = UpdateNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 11, eta_min=0.00015)
    print(
        "Prepared", prefix, control, len(idx), round(monotonic() - start, 2), flush=True
    )
    for epoch in range(11):
        for i in np.array_split(rng.permutation(len(idx)), (len(idx) + 255) // 256):
            extra = (
                np.zeros((len(i), CHANNELS, 240), np.float16)
                if native is None
                else native[i]
            )
            t = torch.from_numpy(np.concatenate([d.tokens[idx[i]], extra], 1)).float()
            a = phase_tensor[i] * (torch.rand(len(i)) > 0.15)
            y = labels[i]
            z = model(t, obs[i], a)
            loss = F.binary_cross_entropy_with_logits(z, y)
            pos, neg = z[y == 1], z[y == 0]
            if len(pos) and len(neg):
                loss = loss + 0.25 * F.softplus(neg[None, :] - pos[:, None]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        print(prefix, control, epoch + 1, round(monotonic() - start, 2), flush=True)
    state = {
        "net": model.eval().state_dict(),
        "digest": d.digest,
        "control": control,
        "center": torch.from_numpy(center),
        "scale": torch.from_numpy(scale),
    }
    suffix = "_control" if control else ""
    torch.save(state, OUT / f"{prefix}_native_rate{suffix}.pt")
    if not full:
        from .research import CACHE

        waves = np.load(CACHE.with_suffix(".waves.npy"), mmap_mode="r")
        model_eval = Predictor(state)
        probs = expit(
            np.concatenate(
                [
                    model_eval.logits(waves[i], d.x[i], d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 32)
                ]
            )
        )
        q = d.x[d.ca, LEVEL] <= cutoff(d)
        print(
            "Calibration",
            metrics(d.y[d.ca], probs),
            metrics(d.y[d.ca][q], probs[q]),
            flush=True,
        )


def flat_counts(x):
    good = (x >= 50) & (x <= 210)
    adjacent = good[:, 1:] & good[:, :-1]
    return np.array([((np.diff(x, axis=1) == 0) & adjacent).sum(), adjacent.sum()])


def profile(d):
    """Compare plateau frequencies by counting valid transitions on fit windows only."""
    aligned = d.phase[d.tr]
    total = np.zeros((2, 2), int)
    result: dict[str, object] = {
        "n": len(d.tr),
        "definition": (
            "Fit-only observed unchanged adjacent FHR values divided by valid adjacent pairs, "
            "excluding gaps. Native retains every scheduled position including unchanged valid readings."
        ),
    }
    for code in np.unique(aligned):
        ids = d.tr[aligned == code]
        index = grid(code)
        group = np.zeros_like(total)
        for batch in np.array_split(ids, (len(ids) + 95) // 96):
            x = d.waves[batch]
            group += np.stack([flat_counts(x), flat_counts(x[:, index])])
        total += group
        result[str(int(code))] = {
            "n": len(ids),
            "length": len(index),
            "raw_flat": float(group[0, 0] / max(1, group[0, 1])),
            "native_flat": float(group[1, 0] / max(1, group[1, 1])),
        }
    result["flat_fraction"] = {
        "raw": float(total[0, 0] / max(1, total[0, 1])),
        "native": float(total[1, 0] / max(1, total[1, 1])),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.profile:
        if args.full or args.control:
            parser.error("--profile uses only the fit partition")
        OUT.mkdir(exist_ok=True, parents=True)
        text = json.dumps(profile(Data()), indent=2, allow_nan=False)
        (OUT / "native_rate_summary.json").write_text(text + "\n", encoding="utf-8")
        print(text)
    else:
        train(args.full, args.control)
