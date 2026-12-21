"""Augment fit groups with shifted crops on a 30-minute feature timeline."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fusion import risk_logit
from .label_process import ordered_pairs
from .latent9 import prepare
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger


def timeline(early, late):
    # The middle ten minutes occur twice, with different encoder edge effects.
    w = torch.linspace(0, 1, 10, dtype=early.dtype, device=early.device)[None, :, None]
    middle = early[:, 10:] * (1 - w) + late[:, :10] * w
    return torch.cat([early[:, :10], middle, late[:, 10:]], 1)


class Scan(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress = nn.Sequential(
            nn.Dropout(0.14), nn.Linear(304, 36), nn.LayerNorm(36), nn.SiLU()
        )
        self.slots = nn.Parameter(torch.zeros(30, 36))
        self.context = nn.Sequential(
            nn.Linear(36 * 3, 40), nn.SiLU(), nn.Dropout(0.15), nn.Linear(40, 32)
        )
        self.selector = nn.Linear(32, 6)
        self.pool = nn.Linear(32, 8)
        self.out = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(114, 40),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(40, 1),
        )

    def forward(self, x, start, public):
        h = self.compress(x)
        loc = start[:, None] + torch.arange(20)
        pos = self.slots[loc]
        delta = F.pad(h[:, 1:] - h[:, :-1], (0, 0, 1, 0))
        u = self.context(torch.cat([h, delta, pos], 2))
        w = torch.softmax(self.selector(u), dim=1)
        a = (start.float() * 0.2 - 1.0)[:, None]
        features = torch.cat(
            [
                (w.transpose(1, 2) @ self.pool(u)).flatten(1),
                u.mean(1),
                u.std(1),
                a,
                public[:, None],
            ],
            dim=1,
        )
        return self.out(features).flatten() + public


def run(d):
    torch.set_num_threads(1)
    pair = ordered_pairs(d, d.tr)
    x = torch.from_numpy(prepare(d))
    tr = torch.from_numpy(pair)
    public = torch.tensor(
        risk_logit(np.load(UPGRADE / "public.npy")), dtype=torch.float32
    )
    start = torch.tensor((d.phase + 1) * 5, dtype=torch.long)
    truth = torch.tensor(d.y, dtype=torch.float32)
    idx = np.r_[d.ca, d.test]
    result = {}
    values = {}
    for strength in (0.0, 0.45, 1.0):
        repeated = []
        for seed in (791, 918, 274):
            torch.manual_seed(seed)
            model = Scan()
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 14, eta_min=0.0002)
            for epoch in range(14):
                model.train()
                for batch in torch.randperm(len(pair)).split(144):
                    p = tr[batch]
                    j = p.flatten()
                    z = model(x[j], start[j], public[j])
                    loss = F.binary_cross_entropy_with_logits(
                        z, truth[j], weight=1.25 - 0.05 * start[j]
                    )
                    if strength:
                        t = timeline(x[p[:, 0]], x[p[:, 1]])
                        shift = torch.randint(1, 10, (len(p),))
                        crop = t[
                            torch.arange(len(p))[:, None],
                            shift[:, None] + torch.arange(20),
                        ]
                        # No full-window public risk is available for a synthetic crop.
                        aux = model(
                            crop, shift, torch.zeros_like(shift, dtype=torch.float32)
                        )
                        loss = loss + strength * F.binary_cross_entropy_with_logits(
                            aux, truth[p[:, 0]]
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
            model.eval()
            with torch.inference_mode():
                repeated.append(
                    torch.cat(
                        [
                            model(x[j], start[j], public[j])
                            for j in np.array_split(idx, 35)
                        ]
                    ).numpy()
                )
            print(strength, seed, flush=True)
        z = np.mean(repeated, axis=0)
        values[str(strength)] = z
        result[str(strength)] = ledger(d, d.ca, z[: len(d.ca)])
        print(result[str(strength)], flush=True)
    choice = max(("0.45", "1.0"), key=lambda k: result[k]["early"] + result[k]["all"])
    report = {"calibration": result, "choice": choice, "holdout": {}}
    write(OUT / "crop.json", report)
    for k in ("0.0", choice):
        report["holdout"][k] = ledger(d, d.test, values[k][len(d.ca) :])
    write(OUT / "crop.json", report)
    print(report["holdout"], flush=True)


if __name__ == "__main__":
    run(Data())
