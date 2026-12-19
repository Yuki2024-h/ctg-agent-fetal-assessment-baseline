"""Masked FHR pretraining and matched single-window supervised controls."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics


def waveform(waves):
    """Ten-second patches, each computed without looking at its neighbors."""
    x = np.asarray(waves, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 4800:
        raise ValueError("Expected 4800 observations per window")
    x = x.reshape(len(x), 120, 40)
    valid = np.isfinite(x) & (x >= 50) & (x <= 210)
    v = np.where(valid, x, 0)
    count = valid.sum(-1).clip(1)
    mean = v.sum(-1) / count
    dev = np.where(valid, v - mean[..., None], 0.0)
    sd = np.sqrt((dev**2).sum(-1) / count)
    ok = valid[..., 1:] & valid[..., :-1]
    delta = np.diff(v, axis=-1) * ok
    magnitude = np.abs(delta)
    n = ok.sum(-1).clip(1)
    quarter = valid.reshape(len(x), 120, 4, 10).sum(-1).clip(1)
    shape = dev.reshape(len(x), 120, 4, 10).sum(-1) / quarter
    feats = np.stack(
        [
            (mean - 140) / 15,
            np.arcsinh(sd / 3),
            np.arcsinh(np.ptp(dev, axis=-1) / 10),
            np.arcsinh(magnitude.sum(-1) / n),
            (magnitude > 0).sum(-1) / n,
            np.arcsinh(magnitude.max(-1) / 5),
            (magnitude > 3).sum(-1) / n,
            np.arcsinh(delta.sum(-1) / 7),
            *(np.arcsinh(shape[..., i] / 3) for i in range(4)),
        ],
        axis=1,
    )
    coverage = valid.mean(-1)[:, None]
    return np.concatenate([feats * coverage, coverage], axis=1).astype(np.float32)


def block(n, m, k, stride=1):
    return nn.Sequential(
        nn.Conv1d(n, m, k, stride, padding=k // 2, bias=False), nn.BatchNorm1d(m), nn.SiLU()
    )


class WaveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(block(13, 24, 5), block(24, 32, 5, 2), block(32, 32, 5))
        self.decoder = nn.Conv1d(32, 24, 1)
        self.events = nn.Sequential(block(28, 24, 5, 2), block(24, 24, 5, 2))
        self.context = nn.Sequential(block(56, 40, 5), block(40, 32, 3))
        self.attend = nn.Conv1d(32, 1, 1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(193),
            nn.Dropout(0.25),
            nn.Linear(193, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 3),
        )

    def reconstruct(self, x):
        # Hide 20-second spans before any convolution. The target never uses labels
        # or segmentation. Exclude heavily missing patches from the loss.
        mask = (torch.rand(len(x), 1, 60, device=x.device) < 0.30).repeat_interleave(2, dim=-1)
        h = self.encoder(x.masked_fill(mask, 0))
        prediction = self.decoder(h).reshape(len(x), 12, 2, 60).transpose(2, 3).flatten(2)
        selected = mask & (x[:, -1:] >= 0.8)
        error = F.smooth_l1_loss(prediction, x[:, :12], reduction="none").mean(1, keepdim=True)
        return (error * selected).sum() / selected.sum().clamp_min(1)

    def forward(self, x, tokens, phase):
        raw = self.encoder(x)
        seg = self.events(tokens)
        h = self.context(torch.cat([raw, seg], dim=1))
        support = F.avg_pool1d(x[:, -1:], 2)
        attention = self.attend(h).clamp(-6, 6).exp() * support

        def pool(v, weight):
            sums = (v * weight).reshape(len(x), -1, 2, 30).sum(-1)
            mass = weight.reshape(len(x), 1, 2, 30).sum(-1)
            return (sums / mass.clamp_min(0.001)).flatten(1)

        stats = torch.cat(
            [pool(raw, support), pool(h, support), pool(h, attention), phase[:, None]], dim=1
        )
        shared, early, late = self.head(stats).unbind(1)
        return shared + (-phase).relu() * early + phase.relu() * late


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.models = []
        for weights in state["nets"]:
            model = WaveNet()
            model.load_state_dict(weights)
            self.models.append(model.eval().to(device))

    @torch.inference_mode()
    def logits(self, waves, tokens, alignment):
        x, t, a = [
            torch.as_tensor(np.asarray(v), device=self.device, dtype=torch.float32)
            for v in (waveform(waves), tokens, alignment)
        ]
        return torch.stack([model(x, t, a) for model in self.models]).mean(0).cpu().numpy()


def train_epoch(model, raw, ids, data, opt, pretrain):
    model.train()
    total = 0.0
    for index in torch.randperm(len(ids)).split(256):
        x = raw[index].float()
        if pretrain:
            loss = model.reconstruct(x)
        else:
            batch = ids[index.numpy()]
            t = torch.from_numpy(data.tokens[batch]).float()
            p = torch.from_numpy(data.phase[batch]).float()
            y = torch.from_numpy(data.y[batch]).float()
            t *= torch.rand(len(t), 1, 1) > 0.1
            p *= torch.rand_like(p) > 0.15
            logits = model(x, t, p)
            loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += float(loss.detach()) * len(x)
    return total / len(ids)


def fit(full=False, seed=173):
    from .research import ROOT, Data

    data = Data()
    ids = np.arange(len(data.y)) if full else data.tr
    raw = torch.empty((len(ids), 13, 120), dtype=torch.float16)
    for i in range(0, len(ids), 128):
        raw[i : i + 128] = torch.from_numpy(waveform(data.waves[ids[i : i + 128]]))
    label = "full" if full else "dev"
    print("Raw training windows", len(ids), flush=True)
    for mode in ["ssl"] if full else ["ssl", "ssl_control"]:
        torch.manual_seed(seed)
        model = WaveNet()
        history = {}
        for stage, epochs in (("pretrain", 5), ("supervised", 10)):
            if mode == "ssl_control" and stage == "pretrain":
                continue
            # Reset supervised randomness so batch order and dropout match.
            torch.manual_seed(seed + (stage == "supervised"))
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
            history[stage] = []
            for epoch in range(epochs):
                value = train_epoch(model, raw, ids, data, opt, stage == "pretrain")
                history[stage].append(value)
                schedule.step()
                print(mode, stage, epoch + 1, round(value, 6), flush=True)
        state = {"nets": [model.state_dict()], "digest": data.digest, "seed": seed}
        torch.save(state, ROOT / f"{label}_{mode}.pt")
        if not full:
            predictor = Predictor(state)
            result = np.concatenate(
                [
                    predictor.logits(data.waves[idx], data.tokens[idx], data.phase[idx])
                    for idx in np.array_split(data.ca, 24)
                ]
            )
            history["calibration"] = metrics(data.y[data.ca], expit(result))
            print(mode, history["calibration"], flush=True)
        (ROOT / f"{label}_{mode}.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.full)
