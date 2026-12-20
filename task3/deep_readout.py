"""Layer-wise location, scale, temporal persistence and phase-dependent readouts."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.special import expit

from .coupling import train
from .deep_maps import CUTS, OUT, cache, signatures
from .evaluation import metrics
from .hard import global_design
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data

# Use paired encoder / decoder depths and corresponding waveform / pattern blocks.
ROUTES = {
    "anatomy": (0, 1, 2, 3, 4, 5, 6),
    "native": (7, 8, 9, 10, 11, 12),
    "flow": (13, 14, 15, 16, 17, 18),
    "decoder": (2, 3, 4, 5, 6, 9, 11, 12),
    "joint": (3, 4, 9, 11, 12, 15, 17, 18),
    "contrast": (3, 9, 11, 15, 17),
}


TIMED = {
    "drift": (3, 9, 11, 15, 17),
    "sustain": (3, 4, 9, 12, 15),
    "traces": (9, 12, 15, 18),
}


def describe(maps, features, kind):
    blocks = []
    for k in (ROUTES | TIMED)[kind]:
        h = maps[:, CUTS[k] : CUTS[k + 1]].astype(np.float32)
        halves = h.reshape(len(h), -1, 2, 30)
        if kind == "drift":
            # First and second orthogonal time moments within each half.
            u = np.linspace(-1, 1, 30, dtype=np.float32)
            stats = [
                halves.mean(-1),
                halves.std(-1),
                (halves * u).mean(-1),
                (halves * (u**2 - (u**2).mean())).mean(-1),
            ]
        elif kind == "sustain":
            minute = halves.reshape(*halves.shape[:-1], 10, 3).mean(-1)
            stats = [halves.mean(-1), halves.std(-1), minute.min(-1), minute.max(-1)]
        elif kind == "traces":
            coarse = halves.reshape(*halves.shape[:-1], 3, 10)
            stats = [coarse.mean(-1), coarse.std(-1)]
        elif kind == "contrast":
            local = halves - halves.mean(-1, keepdims=True)
            motion = np.diff(halves, axis=-1)
            stats = [
                halves.mean(-1),
                halves.std(-1),
                abs(motion).mean(-1),
                np.sqrt(
                    np.maximum((local[:, :, :, :-1] * local[:, :, :, 1:]).mean(-1), 0)
                ),
            ]
        else:
            stats = [halves.mean(-1), halves.std(-1)]
        blocks.extend(t.reshape(len(h), -1) for t in stats)
    return np.column_stack([features, *blocks]).astype(np.float32)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.kind = state["kind"]
        self.center, self.scale, self.beta = (
            state[k].numpy() for k in ("center", "scale", "beta")
        )

    def logits(self, maps, features, alignment):
        raw = describe(maps, features, self.kind)
        return (
            global_design(transform(raw, self.center, self.scale), alignment)
            @ self.beta
        )


def fit(d, maps, kind, full):
    ix = np.arange(len(d.y)) if full else d.tr
    x = np.vstack(
        [
            describe(maps[i], d.x[i], kind)
            for i in np.array_split(ix, 1 + len(ix) // 128)
        ]
    )
    model = train(x, d.y[ix], d.phase[ix])
    model.update(kind=kind, digest=d.digest, encoders=signatures())
    prefix = "full" if full else "dev"
    torch.save(model, OUT / f"{prefix}_{kind}.pt")
    del x
    if full:
        return None
    net = Predictor(model)
    z = np.concatenate(
        [net.logits(maps[i], d.x[i], d.phase[i]) for i in np.array_split(d.ca, 25)]
    )
    low = d.x[d.ca, LEVEL] <= cutoff(d)
    y = d.y[d.ca]
    result = {
        k: metrics(y[m], expit(z[m]))["auroc"]
        for k, m in (
            ("all", np.ones(len(y), bool)),
            ("quiet", low),
            ("early", d.phase[d.ca] < 0),
            ("late", d.phase[d.ca] > 0),
        )
    }
    print(kind, result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--routes", nargs="+", choices=list(ROUTES | TIMED), default=list(ROUTES)
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = Data()
    views = cache(data)
    del data.waves, data.tokens
    report = {}
    for name in args.routes:
        print("Fitting", name, args.full, flush=True)
        report[name] = fit(data, views, name, args.full)
        if not args.full:
            path = (
                "temporal.json" if set(args.routes).issubset(TIMED) else "layers.json"
            )
            write(OUT / path, report)
