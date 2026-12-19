"""Validated, local shared memory maps for Task 3 training experiments."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .cadence import phase
from .evaluation import split
from .fit_events import load_inputs, token_batch
from .train import load_waves

ROOT = Path("runs/task3/research")
CACHE = ROOT.parent / "train.npz"
UPGRADE = ROOT.parent / "upgrade"


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    x, y, groups, _, task2, detail = load_inputs(CACHE, UPGRADE)
    with np.load(CACHE) as source:
        digest = str(source["wave_sha256"])
        waves = load_waves(CACHE, digest)
        base = source["tokens"]
    tokens = np.lib.format.open_memmap(
        ROOT / "tokens.npy", mode="w+", dtype="float16", shape=(len(y), 28, 240)
    )
    alignment = np.empty(len(y), np.float32)
    for start in range(0, len(y), 128):
        ix = slice(start, start + 128)
        alignment[ix] = phase(waves[ix])
        tokens[ix] = token_batch(base, detail, ix)
        if not np.isfinite(tokens[ix]).all():
            raise ValueError("Invalid signal features")
    tokens.flush()
    np.savez(
        ROOT / "index.npz",
        x=x,
        y=y,
        groups=groups,
        alignment=alignment,
        token_digest=hashlib.sha256(tokens.data).hexdigest(),
        digest=digest,
        task2=task2,
    )
    print(len(y), "rows", len(np.unique(groups)), "groups", tokens.shape, flush=True)


class Data:
    def __init__(self):
        with np.load(ROOT / "index.npz") as meta:
            self.digest = str(meta["digest"])
            self.task2 = str(meta["task2"])
            self.y, self.groups, self.phase, self.x = (
                meta[k] for k in ("y", "groups", "alignment", "x")
            )
            self.tr, self.ca, self.test = split(self.groups)
            self.waves = load_waves(CACHE, self.digest)
            self.tokens = np.load(ROOT / "tokens.npy", mmap_mode="r")
            if hashlib.sha256(self.tokens.data).hexdigest() != str(meta["token_digest"]):
                raise ValueError("Regenerate the research cache before training")


if __name__ == "__main__":
    prepare()
