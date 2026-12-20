"""Observe context effects by encoding a continuous 30-minute training trace at 4 Hz."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .context8 import OUT, auc, fit, pairs
from .deep_maps import Readout, signatures
from .domain7 import center
from .fusion import standardized
from .outside import transform
from .refine import write
from .research import Data


def join(waves):
    w = np.asarray(waves, dtype=np.float32)
    if (
        len(w) % 2
        or w.shape[1] != 4800
        or not np.array_equal(w[::2, 2400:], w[1::2, :2400])
    ):
        raise ValueError("Expected verified overlaps")
    x = np.column_stack([w[::2], w[1::2, 2400:]])
    for row in x:
        valid = (row >= 50) & (row <= 210)
        if not valid.any():
            raise ValueError("No FHR support")
        row[~valid] = np.interp(
            np.flatnonzero(~valid), np.flatnonzero(valid), row[valid]
        )
    return x


@torch.inference_mode()
def encode(model, x):
    z = torch.from_numpy(((x[:, None] - 110.0) / 50).clip(-1.2, 2.0))
    w = torch.from_numpy(standardized(x)[:, None])
    p = model.unet(z)
    blocks = []
    for net in model.risk:
        a = net.wave_block3(net.wave_block2(net.wave_block1(w)))
        b = net.pat_block2(net.pat_block1(p))
        a, b = F.avg_pool1d(a, 5), F.avg_pool1d(b, 10)
        fused = net.classifier[:2](torch.cat([a, b], 1).transpose(1, 2)).transpose(1, 2)
        blocks.extend([a, b, fused])
    return torch.cat(blocks, 1).half().numpy()


def descriptors(maps, width):
    x = maps.astype(np.float32).reshape(len(maps), -1, 90 // width, width)
    return np.concatenate([v.reshape(len(x), -1) for v in (x.mean(-1), x.std(-1))], 1)


def load(d, p):
    target = OUT / "continuous.npy"
    meta = OUT / "continuous.npz"
    if meta.exists():
        with np.load(meta) as z:
            if (
                str(z["digest"]) != d.digest
                or list(z["sha"]) != signatures()
                or not np.array_equal(z["pairs"], p)
            ):
                raise ValueError("Stale encoding")
        return np.load(target, mmap_mode="r")
    model = Readout()
    buf = np.lib.format.open_memmap(
        target, mode="w+", dtype=np.float16, shape=(len(p), 512, 90)
    )
    for start in range(0, len(p), 32):
        ix = p[start : start + 32].ravel()
        block = encode(model, join(d.waves[ix]))
        if not np.isfinite(block).all():
            raise ValueError("Invalid maps")
        buf[start : start + len(block)] = block
        if start % 1024 == 0:
            print("Continuous", start, flush=True)
    buf.flush()
    np.savez(meta, digest=d.digest, sha=signatures(), pairs=p)
    return buf


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    tr, ca, te = [pairs(d, i) for i in (d.tr, d.ca, d.test)]
    data = load(d, np.vstack([tr, ca, te]))
    report = {}
    outputs = {}
    for slot in (30, 15):
        raw = np.vstack(
            [
                descriptors(u, slot)
                for u in np.array_split(data[: len(tr) + len(ca)], 110)
            ]
        )
        for kind in ("trace", "both"):
            x = raw
            if kind == "both":
                x = np.column_stack(
                    [d.x[np.vstack([tr, ca])].reshape(len(raw), -1), raw]
                )
            mu, sd = center(x[: len(tr)])
            h = transform(x, mu, sd)
            for reg in (0.025, 0.10):
                key = f"{kind}_{slot}_{reg}"
                b = fit(h[: len(tr)], d.y[tr[:, 0]], reg)
                outputs[key] = h[len(tr) :] @ b[:-1] + b[-1]
                report[key] = auc(d.y[ca[:, 0]], outputs[key])
                np.savez(
                    OUT / f"continuous_{key}.npz", b=b, mu=mu, sd=sd, digest=d.digest
                )
                print(key, report[key], flush=True)
        write(OUT / "continuous.json", report)
        np.savez(OUT / "continuous_cal.npz", pairs=ca, **outputs)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run(Data())
