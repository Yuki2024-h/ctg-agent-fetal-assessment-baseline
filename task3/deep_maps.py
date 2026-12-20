"""Aligned readouts of the public segmentation, native and flow networks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task2Tool, Task3Tool, fill_fhr

from .fusion import standardized
from .research import Data

OUT = Path("runs/task3/deep")
SOURCES = ("task2", "task3_native", "task3_flow")
# Channel limits after each stream. The time axis has sixty 20-second bins.
LAYERS = (16, 32, 64, 128, 64, 32, 16, 32, 64, 128, 32, 64, 64, 32, 64, 128, 32, 64, 64)
CUTS = np.r_[0, np.cumsum(LAYERS)]
WIDTH = sum(LAYERS)


def signatures():
    return [hashlib.sha256(CHECKPOINTS[k].read_bytes()).hexdigest() for k in SOURCES]


def compress(x):
    if x.size(-1) % 60:
        raise ValueError("Expected exact alignment to 20-second tiles")
    return F.avg_pool1d(x, x.size(-1) // 60)


class Readout:
    def __init__(self, device="cpu", include_flow=True):
        self.device = torch.device(device)
        self.unet = Task2Tool(self.device).model.eval()
        self.risk = [
            Task3Tool(self.device, CHECKPOINTS[k]).model.eval()
            for k in (SOURCES[1:] if include_flow else SOURCES[1:2])
        ]

    def layers(self, waves):
        return self.forward(waves)[0]

    @torch.inference_mode()
    def forward(self, waves):
        x = np.stack([fill_fhr(w)[0] for w in waves])
        z = torch.from_numpy(np.clip((x[:, None] - 110) / 50, -1.2, 2.0)).to(
            self.device
        )
        raw = torch.from_numpy(standardized(x)[:, None]).to(self.device)
        net = self.unet
        skips = []
        blocks = []
        for block, pool in zip(net.enc_blocks, net.pools, strict=True):
            z = block(z)
            skips.append(z)
            blocks.append(compress(z))
            z = pool(z)
        z = net.bottleneck(z)
        blocks.append(compress(z))
        for up, adj, dec, skip in zip(
            net.up_samples, net.dec_adjust, net.dec_blocks, reversed(skips), strict=True
        ):
            z = dec(torch.cat([adj(up(z)), skip], 1))
            blocks.append(compress(z))
        p = net.out_conv(z).softmax(1)
        native = None
        for index, model in enumerate(self.risk):
            w = raw
            for conv in (model.wave_block1, model.wave_block2, model.wave_block3):
                w = conv(w)
                blocks.append(compress(w))
            pattern = p
            for conv in (model.pat_block1, model.pat_block2):
                pattern = conv(pattern)
                blocks.append(compress(pattern))
            if index == 0:
                full = torch.cat(
                    [model.wave_gap(w), model.pat_gap(pattern)], 1
                ).squeeze(-1)
                native = model.classifier(full).flatten().cpu().numpy()
            # Apply the original fusion head locally before its last projection.
            merged = torch.cat([blocks[-3], blocks[-1]], 1).transpose(1, 2)
            hidden = model.classifier[1](model.classifier[0](merged))
            blocks.append(hidden.transpose(1, 2))
        if native is None:
            raise ValueError("Missing native classifier")
        return torch.cat(blocks, 1).half().cpu().numpy(), p, native


def cache(d):
    meta = OUT / "maps.npz"
    path = OUT / "maps.npy"
    if meta.exists():
        with np.load(meta) as src:
            data = np.load(path, mmap_mode="r")
            if (
                str(src["digest"]) == d.digest
                and list(src["sha"]) == signatures()
                and data.shape == (len(d.y), WIDTH, 60)
                and str(src["maps"]) == hashlib.sha256(data.data).hexdigest()
            ):
                return data
            raise ValueError("Changed map source or tensor")
    OUT.mkdir(exist_ok=True, parents=True)
    model = Readout()
    data = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(len(d.y), WIDTH, 60)
    )
    for start in range(0, len(d.y), 32):
        ix = slice(start, start + 32)
        z = model.layers(d.waves[ix])
        if not np.isfinite(z).all():
            raise ValueError("Non-finite feature map")
        data[ix] = z
        if start % 1024 == 0:
            print("Aligned feature maps", start, flush=True)
    data.flush()
    np.savez(
        meta,
        sha=signatures(),
        digest=d.digest,
        maps=hashlib.sha256(data.data).hexdigest(),
    )
    return data


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(cache(Data()).shape)
