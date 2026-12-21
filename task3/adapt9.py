"""Fine-tune the final native convolutions, conditional pooling and missing-risk forecast."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task3Tool, fill_fhr

from .fusion import risk_logit, standardized
from .label_process import ordered_pairs
from .refine import read, write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Task3Tool(torch.device("cpu"), CHECKPOINTS["task3_native"]).model
        self.net.requires_grad_(False)
        self.net.wave_block3.requires_grad_(True)
        self.net.pat_block2.requires_grad_(True)
        self.net.classifier.requires_grad_(True)
        self.pool = nn.Parameter(torch.zeros(2, 192))
        self.future = nn.Sequential(
            nn.Linear(385, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 1)
        )

    def forward(self, x, p, a):
        f = self.net
        with torch.no_grad():
            x = f.wave_block2(f.wave_block1(x))
            p = f.pat_block1(p)

        def halves(m):
            return m.reshape(len(a), -1, 2, m.shape[-1] // 2).mean(-1)

        y = torch.cat([halves(f.wave_block3(x)), halves(f.pat_block2(p))], 1)
        level = y.mean(2)
        trend = (y[:, :, 1] - y[:, :, 0]) * 0.5
        w = (self.pool[0] + a[:, None] * self.pool[1]).tanh()
        score = f.classifier[:4](level + w * trend).reshape(-1)
        future = self.future(torch.cat([level, trend, a[:, None]], 1)).flatten()
        return score, future


def run(d):
    torch.set_num_threads(3)
    torch.manual_seed(2175)
    rng = np.random.default_rng(324)
    OUT.mkdir(parents=True, exist_ok=True)
    groups = ordered_pairs(d, d.tr)
    seg = np.load(UPGRADE / "seg.npy", mmap_mode="r")
    if read(UPGRADE / "reference.json")["wave_sha256"] != d.digest:
        raise ValueError("Changed training source")
    x = np.empty((len(d.y), 1, 4800), np.float32)
    for j in np.array_split(np.arange(len(x)), 200):
        x[j, 0] = standardized(np.stack([fill_fhr(d.waves[i])[0] for i in j]))
    net = Forecast()
    avg = deepcopy(net).eval()
    net.eval()
    a = torch.from_numpy(d.phase)
    y = torch.as_tensor(d.y, dtype=torch.float32)
    teacher = risk_logit(np.load(UPGRADE / "public.npy"))
    complement = np.zeros(len(y), np.float32)
    complement[groups] = teacher[groups[:, ::-1]]
    future = torch.from_numpy(complement)
    soft = torch.from_numpy(expit(complement))
    optimizer = torch.optim.AdamW(
        [
            {"params": net.net.parameters(), "lr": 0.00012},
            {"params": net.future.parameters(), "lr": 0.004},
            {"params": [net.pool], "lr": 0.008},
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=4, eta_min=1e-5
    )

    def evaluate(i):
        with torch.no_grad():
            return np.concatenate(
                [
                    avg(torch.from_numpy(x[j]), torch.from_numpy(seg[j]), a[j])[
                        0
                    ].numpy()
                    for j in np.array_split(i, 1 + len(i) // 64)
                ]
            )

    hist = []
    best = -1
    for epoch in range(4):
        net.eval()
        net.future.train()
        order = rng.permutation(groups)
        for step, j in enumerate(np.array_split(order, 1 + len(order) // 40)):
            i = j.ravel()
            z, zhat = net(torch.from_numpy(x[i]), torch.from_numpy(seg[i]), a[i])
            frac = 0.175 * (1.0 - a[i])
            target = y[i] * (1.0 - frac) + frac * soft[i]
            main = F.binary_cross_entropy_with_logits(z, target)
            auxiliary = F.smooth_l1_loss(zhat, future[i].clamp(-5, 5))
            pos = z[y[i] > 0]
            neg = z[y[i] == 0]
            ranking = (
                F.softplus(neg[:, None] - pos[None, :]).mean()
                if len(pos) and len(neg)
                else z.sum() * 0
            )
            loss = main + 0.065 * auxiliary + 0.1 * ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for m, s in zip(avg.parameters(), net.parameters(), strict=True):
                    m.lerp_(s, 0.035)
            if step % 100 == 0:
                print(epoch + 1, step, round(float(loss.detach()), 5), flush=True)
        schedule.step()
        z = evaluate(d.ca)
        record = ledger(d, d.ca, z)
        hist.append(record)
        print(epoch + 1, record, flush=True)
        if record["all"] > best:
            best = record["all"]
            torch.save(avg.state_dict(), OUT / "adapt.pt")
    avg.load_state_dict(torch.load(OUT / "adapt.pt", weights_only=True))
    cal = evaluate(d.ca)
    test = evaluate(d.test)
    np.savez(
        OUT / "adapt.npz",
        cal=cal,
        test=test,
        cal_indices=d.ca,
        test_indices=d.test,
        digest=d.digest,
    )
    report = {"calibration": hist, "holdout": ledger(d, d.test, test)}
    print(report, flush=True)
    write(OUT / "adapt.json", report)


if __name__ == "__main__":
    run(Data())
