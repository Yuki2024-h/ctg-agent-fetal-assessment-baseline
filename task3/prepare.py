"""Build a private, local training cache. Never publish per-record arrays."""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import (
    N,
    fingerprints,
    group_windows,
    read_probabilities,
    read_rows,
    read_wave,
)
from .features import extract


def describe(args):
    row, seg_root = args
    wave = read_wave(row["path"])
    features, tokens = extract(wave, read_probabilities(seg_root, row["record_id"]))
    return features, tokens, fingerprints(wave), wave


def prepare(manifest, root, target, workers=4, seg_root=None):
    if target.suffix != ".npz":
        raise ValueError("Expected an .npz output path")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        _build_cache(manifest, root, temp, workers, seg_root)
        os.replace(temp.with_suffix(".waves.npy"), target.with_suffix(".waves.npy"))
        os.replace(temp, target)


def _build_cache(manifest, root, target, workers, seg_root):
    rows = read_rows(manifest, root, training=True)
    raw = np.lib.format.open_memmap(
        target.with_suffix(".waves.npy"), mode="w+", dtype="float32", shape=(len(rows), N)
    )
    names, features, tokens, keys = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (f, t, key, wave) in enumerate(
            pool.map(describe, ((r, seg_root) for r in rows), chunksize=32)
        ):
            if i == 0:
                names = list(f)
            if list(f) != names:
                raise ValueError("Inconsistent feature schema")
            features.append(list(f.values()))
            tokens.append(t)
            keys.append(key)
            raw[i] = wave
            if (i + 1) % 2000 == 0:
                print(i + 1, "/", len(rows), flush=True)
    groups = group_windows(keys, [r["source"] for r in rows])
    raw.flush()
    np.savez(
        target,
        X=np.asarray(features, dtype=np.float32),
        tokens=np.stack(tokens),
        names=names,
        y=[r["label"] for r in rows],
        groups=groups,
        ids=[r["record_id"] for r in rows],
        segmented=seg_root is not None,
        wave_sha256=hashlib.sha256(raw.data).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    print(len(rows), "rows,", len(set(groups)), "groups,", len(names), "features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seg-root", type=Path, help="Optional matching Task 2 NPZ directory")
    args = parser.parse_args()
    prepare(
        args.manifest or args.input_root / "task3/manifests/train.csv",
        args.input_root,
        args.output,
        args.workers,
        args.seg_root,
    )
