"""Domain-specific centering and shared/private ranking on frozen feature maps."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .cross_rank import Encoders, prepare, signatures
from .data import fingerprints
from .evaluation import metrics
from .hard import OUT as V6
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data
from .transfer import additional

OUT = V6.parent / "deep"


def describe(maps):
    # Task 4 does not need handcrafted tokens. Use the two independent frozen streams.
    z = np.asarray(maps[:, 28:], dtype=np.float32)
    halves = z.reshape(len(z), 256, 2, 30)
    rough = np.mean(np.abs(np.diff(z, axis=-1)), axis=-1)
    extremes = np.partition(z, -4, axis=-1)[:, :, -4:].mean(-1)
    return np.column_stack(
        [
            halves.mean(-1).reshape(len(z), -1),
            halves.std(-1).reshape(len(z), -1),
            rough,
            extremes,
        ]
    )


def encode_source(d, root):
    if root is None:
        with np.load(V6 / "domain.npz") as data:
            waves, y, g = data["x"], data["y"], data["groups"]
        seen = {k for w in d.waves for k in fingerprints(w) if k}
        if any(k in seen for w in waves for k in fingerprints(w) if k):
            raise ValueError("Overlapping source and target")
    else:
        waves, y, g = additional(root, d.waves)
    if len(np.unique(g)) != len(y):
        raise ValueError("Check source grouping")
    encoder = Encoders("cpu")
    rows = []
    for idx in np.array_split(np.arange(len(waves)), 1 + len(waves) // 40):
        rows.append(
            describe(
                encoder.maps(
                    waves[idx], np.zeros((len(idx), 28, 240), np.float16)
                ).numpy()
            )
        )
    source = np.vstack(rows)
    np.savez(
        OUT / "domain7_source.npz", x=source, y=y, sha=signatures(), digest=d.digest
    )
    print("Prepared", source.shape, flush=True)


def center(raw):
    lo, mid, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    return mid, np.where(hi > lo, 0.5 * (hi - lo), 1.0)


def train(target, y, phase, extra, source_labels):
    mid, scale = center(target)
    x = transform(target, mid, scale)
    source = transform(extra, *center(extra)) if len(extra) else extra
    coeffs = solve(x, y, phase, source, source_labels)
    return {
        "center": torch.from_numpy(mid),
        "scale": torch.from_numpy(scale),
        "beta": torch.from_numpy(coeffs),
        "encoders": signatures(),
    }


def solve(x, y, phase, source, source_labels):
    # Each input channel has a shared coefficient, a target phase interaction,
    # and a source-private residual, with separate prevalence intercepts.
    width = x.shape[1]

    def objective(b):
        common, delta, private = b[:-3].astype(np.float32).reshape(3, width)
        z = x @ common + 0.36 * phase * (x @ delta) + b[-3] + b[-2] * phase
        g = (expit(z) - y) / len(y)
        value = np.mean(np.logaddexp(0, z) - z * y)
        gc = x.T @ g.astype(np.float32)
        gd = 0.36 * (x.T @ (g * phase).astype(np.float32))
        gp = np.zeros_like(gc)
        bias = 0.0
        if len(source):
            u = source @ (common + private) + b[-1]
            s = 0.20 * (expit(u) - source_labels) / len(u)
            value += 0.20 * np.mean(np.logaddexp(0, u) - u * source_labels)
            gp = source.T @ s.astype(np.float32)
            gc += gp
            bias = s.sum()
        grad = np.r_[gc, gd, gp, g.sum(), g @ phase, bias]
        penalty = 0.025 * (b[:-3] @ b[:-3])
        grad[:-3] += 0.05 * b[:-3]
        return value + penalty, grad

    res = minimize(
        objective,
        np.zeros(3 * width + 3),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 250, "ftol": 1e-8, "maxls": 40},
    )
    if not res.success:
        raise RuntimeError(res.message)
    # Drop the source-private slope and offset at deployment.
    return np.r_[res.x[: 2 * width], res.x[-3:-1]].astype(np.float32)


class Predictor:
    def __init__(self, state, device="cpu"):
        if state["encoders"] != signatures():
            raise ValueError("Mismatched encoders")
        self.mid, self.scale, self.beta = [
            state[k].numpy() for k in ("center", "scale", "beta")
        ]

    def logits(self, maps, features, alignment):
        x = transform(describe(maps), self.mid, self.scale)
        a = np.asarray(alignment)
        w, v = np.split(self.beta[:-2], 2)
        return x @ w + 0.36 * a * (x @ v) + self.beta[-2] + self.beta[-1] * a


def fit(d, full):
    with np.load(OUT / "domain7_source.npz") as src:
        if str(src["digest"]) != d.digest or list(src["sha"]) != signatures():
            raise ValueError("Mismatched source cache")
        source, y = src["x"], src["y"]
    data = prepare(d)
    del d.tokens, d.waves
    ids = np.arange(len(d.y)) if full else d.tr
    raw = np.vstack(
        [describe(data[i]) for i in np.array_split(ids, 1 + len(ids) // 100)]
    )
    validation = data[d.ca] if not full else None
    del data
    report: dict[str, object] = {
        "source_windows": len(y),
        "source_positive": int(y.sum()),
    }
    print("Source adaptation", full, raw.shape, flush=True)
    for suffix, n in (("", len(y)), ("_control", 0)):
        state = train(raw, d.y[ids], d.phase[ids], source[:n], y[:n])
        state["digest"] = d.digest
        name = "domain7" + suffix
        prefix = "full" if full else "dev"
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if validation is not None:
            model = Predictor(state)
            p = expit(
                np.concatenate(
                    [
                        model.logits(validation[i], d.x[d.ca[i]], d.phase[d.ca[i]])
                        for i in np.array_split(np.arange(len(d.ca)), 32)
                    ]
                )
            )
            q = d.x[d.ca, LEVEL] <= cutoff(d)
            report[name] = {
                k: metrics(d.y[d.ca][m], p[m])["auroc"]
                for k, m in (("all", np.ones(len(q), bool)), ("quiet", q))
            }
            print(name, report[name], flush=True)
    if not full:
        write(OUT / "domain7.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--local-cache", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    d = Data()
    if not (OUT / "domain7_source.npz").exists():
        encode_source(d, None if args.local_cache else args.input_root)
    fit(d, args.full)
