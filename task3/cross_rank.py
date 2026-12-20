"""Joint local ranking over frozen segmentation and waveform feature maps."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task2Tool, Task3Tool, fill_fhr

from .evaluation import metrics
from .fusion import standardized
from .hard import OUT
from .pulse_rank import paired_loss
from .quiet_data import LEVEL, cutoff
from .research import Data


def signatures():
    return [
        hashlib.sha256(CHECKPOINTS[k].read_bytes()).hexdigest()
        for k in ("task2", "task3_native")
    ]


class Encoders:
    def __init__(self, device):
        self.device = torch.device(device)
        self.events = Task2Tool(self.device).model.eval()
        self.risk = Task3Tool(self.device, CHECKPOINTS["task3_native"]).model.eval()

    @torch.inference_mode()
    def maps(self, waves, tokens):
        x = np.stack([fill_fhr(w)[0] for w in waves])
        t = torch.as_tensor(
            np.array(tokens, dtype=np.float16), device=self.device
        ).float()
        v = torch.from_numpy(standardized(x)[:, None]).to(self.device)
        u = torch.from_numpy(np.clip((x[:, None] - 110) / 50, -1.2, 2.0)).to(
            self.device
        )
        for block, pool in zip(self.events.enc_blocks, self.events.pools, strict=True):
            u = pool(block(u))
        u = self.events.bottleneck(u)
        net = self.risk
        v = net.wave_block3(net.wave_block2(net.wave_block1(v)))
        h = [F.avg_pool1d(stream, stream.shape[-1] // 60) for stream in (t, u, v)]
        return torch.cat(h, 1).half()


class LocalRank(nn.Module):
    """Time-matched cross-stream interactions and evidence pooling."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm1d(284),
            nn.Dropout1d(0.15),
            nn.Conv1d(284, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.local = nn.Sequential(
            nn.Conv1d(66, 48, 5, padding=2, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.gate = nn.Conv1d(48, 4, 1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(257),
            nn.Dropout(0.4),
            nn.Linear(257, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )

    def forward(self, x, a):
        h = self.stem(x.float())
        time = torch.linspace(-1, 1, 60, device=x.device)[None, None, :].expand(
            len(x), 1, -1
        )
        phase = a[:, None, None].expand_as(time)
        local = self.local(torch.cat([h, time, phase], 1))
        attention = self.gate(local).softmax(-1)[:, :, None, :]
        selected = (attention * local.reshape(len(x), 4, 12, 60)).sum(-1).flatten(1)
        pieces = [
            h.mean(-1),
            local[:, :, :30].mean(-1),
            local[:, :, 30:].mean(-1),
            local.amax(-1),
            selected,
            a[:, None],
        ]
        return self.head(torch.cat(pieces, 1)).flatten()


class Predictor:
    def __init__(self, state, device="cpu"):
        if signatures() != state["encoders"]:
            raise ValueError("Unexpected public weights")
        self.encoders = Encoders(device)
        self.pooled = state.get("pooled")
        self.nets = []
        for params in state["nets"]:
            net = LocalRank()
            net.load_state_dict(params)
            self.nets.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        x = self.encoders.maps(waves, tokens)
        a = torch.as_tensor(alignment, dtype=torch.float32, device=x.device)
        score = torch.stack([net(x, a) for net in self.nets]).mean(0).cpu().numpy()
        if self.pooled is None:
            return score
        from .coupling import pooled_score

        other = pooled_score(x.cpu().numpy(), features, alignment, self.pooled)
        w, v = self.pooled["common"], self.pooled["phase"]
        return (w[0] + v[0] * alignment) * score + (w[1] + v[1] * alignment) * other


def prepare(d):
    path = OUT / "encoders.npy"
    ids = OUT / "encoders.npz"
    if path.is_file() and ids.is_file():
        with np.load(ids) as meta:
            if d.digest == str(meta["digest"]) and list(meta["sha"]) == signatures():
                data = np.load(path, mmap_mode="r")
                if hashlib.sha256(data.data).hexdigest() == str(meta["data"]):
                    return data
        raise ValueError("Unexpected encoder data")
    models = Encoders("cpu")
    data = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(len(d.y), 284, 60)
    )
    for start in range(0, len(d.y), 32):
        i = slice(start, start + 32)
        data[i] = models.maps(d.waves[i], d.tokens[i]).numpy()
        if start % 2048 == 0:
            print("Feature maps", start, flush=True)
    data.flush()
    np.savez(
        ids,
        digest=d.digest,
        sha=signatures(),
        data=hashlib.sha256(data.data).hexdigest(),
    )
    return data


@torch.inference_mode()
def evaluate(states, x, a, idx):
    models = []
    for state in states:
        net = LocalRank()
        net.load_state_dict(state)
        models.append(net.eval())

    def score(j):
        inp = torch.from_numpy(x[j])
        return torch.stack([net(inp, a[j]) for net in models]).mean(0).numpy()

    return expit(np.concatenate([score(i) for i in np.array_split(idx, 24)]))


def fit(full):
    d = Data()
    OUT.mkdir(parents=True, exist_ok=True)
    low = d.x[:, LEVEL] <= cutoff(d)
    x = prepare(d)
    del d.waves, d.tokens
    y = torch.from_numpy(d.y).float()
    a = torch.from_numpy(d.phase).float()
    q = torch.from_numpy(low)
    ix = np.arange(len(y)) if full else d.tr
    states = []
    for seed in (144, 901):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = LocalRank()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.035)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=0.0001)
        for epoch in range(10):
            net.train()
            for ids in np.array_split(rng.permutation(ix), 1 + len(ix) // 192):
                z = net(torch.from_numpy(x[ids]), a[ids])
                loss = F.binary_cross_entropy_with_logits(z, y[ids])
                if epoch >= 2:
                    loss = loss + 0.45 * paired_loss(z, y[ids], a[ids], q[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            schedule.step()
            print("Joint ranking", seed, epoch + 1, flush=True)
        states.append(net.eval().state_dict())
        if not full:
            p = evaluate(states, x, a, d.ca)
            mask = low[d.ca]
            print(metrics(d.y[d.ca], p), metrics(d.y[d.ca][mask], p[mask]), flush=True)
    prefix = "full" if full else "dev"
    torch.save(
        {"digest": d.digest, "encoders": signatures(), "nets": states},
        OUT / f"{prefix}_cross_rank.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
