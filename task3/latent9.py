"""Latent event scenarios learned jointly with a one-window temporal classifier."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .deep_maps import cache
from .deep_sequence import bases, compress
from .fusion import risk_logit
from .label_process import ordered_pairs
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features


def target(d, p):
    # A separated future (or past) interval. Only fit records supply targets.
    _, u = load_features(d)
    h = u[:, : u.shape[1] // 2]
    unseen = np.column_stack([h[p[:, 1], -11], h[p[:, 0], -12]])
    scenario = np.zeros(len(d.y), int)
    for k in (0, 1):
        z = unseen[:, k]
        scenario[p[:, k]] = np.searchsorted(np.quantile(z, [0.15, 0.35, 0.65, 0.85]), z)
    return scenario


def minutes(maps, axes):
    h = (
        compress(maps, axes)
        .transpose(0, 2, 1)
        .astype(np.float32)
        .reshape(len(maps), 20, 3, -1)
    )
    return np.concatenate([h.mean(2), h.std(2)], 2)


def prepare(d):
    path = OUT / "minutes.npy"
    if path.exists() and (OUT / "minutes.npz").exists():
        with np.load(OUT / "minutes.npz") as info:
            if str(info["digest"]) != d.digest or not np.array_equal(info["tr"], d.tr):
                raise ValueError("Changed training split")
        return np.load(path)
    maps = cache(d)
    axes = bases(maps[np.random.default_rng(49).choice(d.tr, 1250, replace=False)])
    data = []
    for j in np.array_split(np.arange(len(d.y)), 250):
        data.append(minutes(maps[j], axes))
    x = np.vstack(data).astype(np.float32)
    np.save(path, x)
    np.savez(OUT / "minutes.npz", digest=d.digest, tr=d.tr)
    return x


class Scenarios(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Dropout(0.12), nn.Linear(304, 40), nn.LayerNorm(40), nn.SiLU()
        )
        self.key = nn.Linear(40, 4)
        self.value = nn.Linear(40, 16)
        self.bias = nn.Parameter(torch.zeros(2, 20, 4))
        self.combine = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(64 + 120 + 2, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 11),
        )

    def forward(self, x, a, base):
        h = self.reduce(x)
        choice = torch.softmax(
            self.key(h) + self.bias[0] + self.bias[1] * a[:, None, None], dim=1
        )
        pool = choice.transpose(1, 2) @ self.value(h)
        trend = h[:, 10:].mean(1) - h[:, :10].mean(1)
        context = torch.cat(
            [pool.flatten(1), h.mean(1), h.std(1), trend, a[:, None], base[:, None]], 1
        )
        fields = self.combine(context)
        logits = fields[:, :5]
        custom = base[:, None] + fields[:, 5:6] + fields[:, 6:]
        log_weights = F.log_softmax(logits, dim=1)
        log_pos = torch.logsumexp(log_weights + F.logsigmoid(custom), dim=1)
        log_neg = torch.logsumexp(log_weights + F.logsigmoid(-custom), dim=1)
        return log_pos - log_neg, logits, custom


def train_epochs(
    x, a, y, base, pair, seed, *, scenario=None, strength=0.0, objective=None
):
    """Shared fixed-seed optimizer for the three transfer ablations and release."""
    torch.manual_seed(seed)
    model = Scenarios()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00012)
    for epoch in range(12):
        model.train()
        for step in torch.randperm(len(pair)).split(128):
            ix = pair[step.numpy()].ravel()
            logits, latent, condition = model(x[ix], a[ix], base[ix])
            label = y[ix]
            if objective is None:
                own = F.binary_cross_entropy_with_logits(
                    logits, label, reduction="none"
                )
                loss = ((1.0 - 0.25 * a[ix]) * own).mean()
            else:
                loss = objective(logits, ix)
            if strength and scenario is not None:
                known = condition.gather(1, scenario[ix, None]).flatten()
                aux = F.cross_entropy(
                    latent, scenario[ix]
                ) + F.binary_cross_entropy_with_logits(known, label)
                loss = loss + strength * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()
        if epoch in (3, 7, 11):
            yield model.eval()


@torch.inference_mode()
def evaluate(model, x, a, base, idx):
    return torch.cat(
        [model(x[j], a[j], base[j])[0] for j in np.array_split(idx, 32)]
    ).numpy()


def final_model(steps):
    # The generator yields three views of one changing network.
    return list(steps)[-1]


def run(d):
    torch.set_num_threads(2)
    pair = ordered_pairs(d, d.tr)
    scenario = torch.as_tensor(target(d, pair), dtype=torch.long)
    x = torch.from_numpy(prepare(d))
    a = torch.as_tensor(d.phase, dtype=torch.float32)
    base = torch.as_tensor(
        risk_logit(np.load(UPGRADE / "public.npy")), dtype=torch.float32
    )
    y = torch.as_tensor(d.y, dtype=torch.float32)
    result = {}
    values = {}
    for strength in (0.0, 0.65):
        repeated = []
        for seed in (17, 741, 1287):
            steps = train_epochs(
                x, a, y, base, pair, seed, scenario=scenario, strength=strength
            )
            snapshots = [
                evaluate(model, x, a, base, np.r_[d.ca, d.test]) for model in steps
            ]
            repeated.append(np.stack(snapshots))
            print("scenario", strength, seed, flush=True)
        avg = np.mean(repeated, axis=0)
        for k, z in zip(("4", "8", "12", "mean"), [*avg, avg.mean(0)], strict=True):
            key = f"{strength}_{k}"
            values[key] = z
            result[key] = ledger(d, d.ca, z[: len(d.ca)])
    choices = {
        str(s): max(
            (k for k in result if k.startswith(str(s) + "_")),
            key=lambda k: result[k]["early"] + result[k]["all"],
        )
        for s in (0.0, 0.65)
    }
    report = {"calibration": result, "choice": choices, "holdout": {}}
    write(OUT / "latent.json", report)
    scores = {}
    for k, key in choices.items():
        cal, test = np.split(values[key], [len(d.ca)])
        report["holdout"][k] = ledger(d, d.test, test)
        scores[k + "_cal"], scores[k + "_test"] = cal, test
    print(report["holdout"], flush=True)
    np.savez(
        OUT / "latent.npz",
        **scores,
        digest=d.digest,
        cal_indices=d.ca,
        test_indices=d.test,
    )
    write(OUT / "latent.json", report)


if __name__ == "__main__":
    run(Data())
