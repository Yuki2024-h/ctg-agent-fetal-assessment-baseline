"""Compare frozen local classifiers to low-rank adaptation at 20-second resolution."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task3Tool

from .deep_maps import CUTS, OUT, cache
from .evaluation import metrics
from .pulse_rank import paired_loss
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data


def streams(maps):
    parts = [maps[:, CUTS[k] : CUTS[k + 1]] for k in (9, 11, 15, 17)]
    return np.concatenate(parts, axis=1).transpose(0, 2, 1).copy()


class Adapter(nn.Module):
    def __init__(self, name, adapt):
        super().__init__()
        net = Task3Tool(torch.device("cpu"), CHECKPOINTS[name]).model
        self.pre = net.classifier[0].requires_grad_(False)
        self.output = net.classifier[3].requires_grad_(False)
        self.left = nn.Linear(192, 8, bias=False)
        self.right = nn.Linear(8, 64, bias=False)
        nn.init.zeros_(self.right.weight)
        self.adapt = adapt

    def forward(self, x):
        pooled = self.output(torch.relu(self.pre(x.mean(1))))
        local = self.pre(x)
        if self.adapt:
            local = local + self.right(self.left(x))
        return pooled, torch.relu(local)


class Local(nn.Module):
    def __init__(self, adapt):
        super().__init__()
        self.native = Adapter("task3_native", adapt)
        self.flow = Adapter("task3_flow", adapt)
        self.pool = nn.Sequential(
            nn.BatchNorm1d(128),
            nn.Dropout1d(0.12),
            nn.Conv1d(128, 48, 1, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.tail = nn.Sequential(
            nn.BatchNorm1d(48 * 6 + 3),
            nn.Dropout(0.3),
            nn.Linear(48 * 6 + 3, 56),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(56, 1),
        )

    def forward(self, x, a):
        native, h = self.native(x[:, :, :192])
        flow, g = self.flow(x[:, :, 192:])
        embedded = self.pool(torch.cat([h, g], -1).transpose(1, 2))
        left, right = embedded.chunk(2, -1)
        stats = [
            native,
            flow,
            a[:, None],
            left.mean(-1),
            right.mean(-1),
            left.std(-1),
            right.std(-1),
            embedded.amax(-1),
            a[:, None] * (right.mean(-1) - left.mean(-1)),
        ]
        return (0.6 * native + self.tail(torch.cat(stats, 1))).flatten()


def run(d):
    tr, v = d.tr, d.ca
    maps = cache(d)

    def extract(view, ix):
        return torch.from_numpy(
            np.vstack(
                [streams(view[j]) for j in np.array_split(ix, 1 + len(ix) // 128)]
            )
        )

    data = extract(maps, tr)
    valid = extract(maps, v)
    del maps
    a = torch.tensor(d.phase[tr], dtype=torch.float32)
    ac = torch.tensor(d.phase[v], dtype=torch.float32)
    q = d.x[:, LEVEL] <= cutoff(d)
    quiet = torch.tensor(q[tr])
    y = torch.tensor(d.y[tr], dtype=torch.float32)
    report = {}
    for adapt in (True, False):
        results = []
        for seed in (137, 511):
            torch.manual_seed(seed)
            model = Local(adapt)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 9, eta_min=0.0002)
            for epoch in range(9):
                model.train()
                for j in torch.randperm(len(tr)).split(192):
                    z = model(data[j].float(), a[j])
                    loss = F.binary_cross_entropy_with_logits(z, y[j])
                    if epoch >= 3:
                        loss = loss + 0.3 * paired_loss(z, y[j], a[j], quiet[j])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sched.step()
                print("adapt", adapt, seed, epoch + 1, flush=True)
            model.eval()
            with torch.inference_mode():
                results.append(
                    torch.cat(
                        [
                            model(valid[j].float(), ac[j])
                            for j in torch.arange(len(v)).split(192)
                        ]
                    ).numpy()
                )
            name = "rank8" if adapt else "frozen"
            prob = expit(np.mean(results, axis=0))
            report[name] = {
                key: metrics(d.y[v][mask], prob[mask])["auroc"]
                for key, mask in (
                    ("all", np.ones(len(v), bool)),
                    ("quiet", q[v]),
                    ("early", d.phase[v] < 0),
                    ("late", d.phase[v] > 0),
                )
            }
            print(name, report[name], flush=True)
        write(OUT / "adapter.json", report)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run(Data())
