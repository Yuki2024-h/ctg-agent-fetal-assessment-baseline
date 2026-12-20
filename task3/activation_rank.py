"""Recover local morphology before the public convolutional model averages each trace."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import torch
from scipy.special import expit

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task3Tool, fill_fhr

from .evaluation import metrics
from .fusion import standardized
from .hard import OUT, global_design, global_fit
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import Data
from .trajectory import trends


def fingerprint():
    return hashlib.sha256(CHECKPOINTS["task3_native"].read_bytes()).hexdigest()


@torch.inference_mode()
def activation(net, waves, tokens):
    """Pool each of the public waveform filters by support, time and event prominence."""
    x = np.stack([fill_fhr(w)[0] for w in waves])
    raw = torch.from_numpy(standardized(x)[:, None]).to(next(net.parameters()).device)
    h = net.wave_block3(net.wave_block2(net.wave_block1(raw)))
    # 300 four-second tiles aligned with 240 five-second event tokens.
    t = torch.as_tensor(np.array(tokens, dtype=np.float16), device=h.device).float()
    weights = torch.nn.functional.interpolate(
        t[:, [20, 21, 27]], size=h.shape[-1], mode="linear", align_corners=False
    ).clip(0, 1)
    support = weights[:, 2:]
    mean = (h * support).sum(-1) / support.sum(-1).clamp_min(1)
    features = [mean]
    for side, mask in zip(h.chunk(2, -1), support.chunk(2, -1), strict=True):
        z = side * mask
        avg = z.sum(-1) / mask.sum(-1).clamp_min(1)
        features.extend([avg, z.topk(6, -1).values.mean(-1), z.std(-1)])
    for mask in weights[:, :2].split(1, 1):
        features.append(((h - mean[:, :, None]) * mask).sum(-1) / (mask.sum(-1) + 4))
    return torch.cat(features, dim=1).cpu().numpy()


class Predictor:
    def __init__(self, state, device="cpu"):
        if state["native"] != fingerprint():
            raise ValueError("Mismatched public waveform filters")
        self.net = Task3Tool(
            torch.device(device), CHECKPOINTS["task3_native"]
        ).model.eval()
        self.mid, self.scale, self.beta = (
            state[k].numpy() for k in ("center", "scale", "beta")
        )

    def logits(self, waves, features, tokens, alignment):
        x = np.column_stack(
            [features, trends(tokens), activation(self.net, waves, tokens)]
        )
        return (
            global_design(transform(x, self.mid, self.scale), np.asarray(alignment))
            @ self.beta
        )


def fit(full):
    d = Data()
    ix = np.arange(len(d.y)) if full else d.tr
    net = Task3Tool(torch.device("cpu"), CHECKPOINTS["task3_native"]).model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "activation.npz"
    if path.exists():
        with np.load(path) as src:
            if str(src["digest"]) != d.digest or str(src["native"]) != fingerprint():
                raise ValueError("Stale activation features")
            views = src["data"]
    else:
        rows = []
        for start in range(0, len(d.y), 48):
            i = slice(start, start + 48)
            rows.append(activation(net, d.waves[i], d.tokens[i]))
            if start % 2400 == 0:
                print("Activation", start, flush=True)
        views = np.vstack(rows)
        np.savez(path, data=views, digest=d.digest, native=fingerprint())

    def build(j):
        return np.column_stack([d.x[j], trends(d.tokens[j]), views[j]])

    raw = np.vstack([build(i) for i in np.array_split(ix, 1 + len(ix) // 96)])
    lo, mid, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, (hi - lo) * 0.5, 1.0)
    x = transform(raw, mid, scale)
    low = d.x[:, LEVEL] <= cutoff(d)
    beta = global_fit(x, d.y[ix], d.phase[ix], low[ix])
    state = {
        "digest": d.digest,
        "center": torch.from_numpy(mid),
        "native": fingerprint(),
        "scale": torch.from_numpy(scale),
        "beta": torch.from_numpy(beta),
    }
    prefix = "full" if full else "dev"
    torch.save(state, OUT / f"{prefix}_activation_rank.pt")
    if not full:
        z = transform(
            np.vstack([build(i) for i in np.array_split(d.ca, 36)]), mid, scale
        )
        p = expit(global_design(z, d.phase[d.ca]) @ beta)
        truth = d.y[d.ca]
        mask = low[d.ca]
        print(metrics(truth, p), metrics(truth[mask], p[mask]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
