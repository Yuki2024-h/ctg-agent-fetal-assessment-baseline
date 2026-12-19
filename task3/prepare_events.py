"""Build local, record-aligned signal and event views for the upgrade."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .selection import select_signal


def prepare(cache, folder):
    with np.load(cache) as data:
        digest = str(data["wave_sha256"])
    info = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    raw = np.load(cache.with_suffix(".waves.npy"), mmap_mode="r")
    seg = np.load(folder / "seg.npy", mmap_mode="r")
    if (
        hashlib.sha256(raw.data).hexdigest() != digest
        or info["wave_sha256"] != digest
        or hashlib.sha256(seg.data).hexdigest() != info["seg_sha256"]
    ):
        raise ValueError("Mismatched Task 2 cache. Re-run task3.reference")
    with TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp)
        schema, first = select_signal(raw[0], seg[0])
        x = np.empty((len(raw), len(schema)), dtype=np.float32)
        t = np.lib.format.open_memmap(
            out / "signal.npy", mode="w+", dtype="float32", shape=(len(raw), *first.shape)
        )
        for i in range(len(raw)):
            f, t[i] = select_signal(raw[i], seg[i])
            if list(f) != list(schema):
                raise ValueError("Inconsistent feature keys")
            x[i] = list(f.values())
            if (i + 1) % 5000 == 0:
                print(i + 1, flush=True)
        t.flush()
        np.savez(
            out / "events.npz",
            X=x,
            names=list(schema),
            wave_sha256=digest,
            task2_sha256=info["task2_sha256"],
            signal_sha256=hashlib.sha256(t.data).hexdigest(),
        )
        del t
        for name in ("signal.npy", "events.npz"):
            (out / name).replace(folder / name)
    print("Prepared", x.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/upgrade"))
    args = parser.parse_args()
    prepare(args.cache, args.output)
