"""Replay the upstream public checkpoint and cache its frozen Task 2 outputs locally."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task2Tool, Task3Tool, fill_fhr

from .evaluation import metrics, split
from .fusion import segment, standardized
from .train import load_waves


@torch.inference_mode()
def replay(cache, output, device, batch_size):
    output.mkdir(parents=True, exist_ok=True)
    with np.load(cache) as data:
        y, groups = data["y"], data["groups"]
        digest = str(data["wave_sha256"])
    waves = load_waves(cache, digest)
    train, calibration, test = split(groups)
    segmenter = Task2Tool(device)
    classifier = Task3Tool(device, CHECKPOINTS["task3_native"])
    paths = output / "seg.npy", output / "reference.json"
    paths[1].unlink(missing_ok=True)
    seg = np.lib.format.open_memmap(paths[0], mode="w+", dtype="float32", shape=(len(y), 3, 4800))
    result = np.empty(len(y))
    for name, ids in (("holdout", test), ("calibration", calibration), ("fit", train)):
        for start in range(0, len(ids), batch_size):
            idx = ids[start : start + batch_size]
            filled = np.stack([fill_fhr(waves[i])[0] for i in idx])
            probs = segment(segmenter.model, filled)
            raw = torch.from_numpy(standardized(filled)[:, None]).to(device)
            result[idx] = classifier.model(raw, probs).flatten().cpu().numpy()
            seg[idx] = probs.cpu().numpy()
            if start % (batch_size * 160) == 0:
                print(name, start, len(ids), flush=True)
        print(name, metrics(y[ids], result[ids]), flush=True)
    seg.flush()
    # Cross-check the optimization against the unmodified, single-record tools.
    differences = []
    for i in test[:16]:
        p = np.asarray(segmenter.run(waves[i])["probabilities"])
        single = classifier.run(waves[i], p)["risk_probability"]
        if not isinstance(single, float):
            raise TypeError("Unexpected reference risk type")
        differences.append(abs(result[i] - single))
    if max(differences) > 1e-4:
        raise ValueError("Batch vs single-record replay mismatch")
    report = {
        "description": "Public Task 3 checkpoint replay. Training overlap possible. Not a test score.",
        "holdout": metrics(y[test], result[test]),
        "max_abs_difference_16": float(max(differences)),
        "wave_sha256": digest,
        "seg_sha256": hashlib.sha256(seg.data).hexdigest(),
        "task2_sha256": hashlib.sha256(CHECKPOINTS["task2"].read_bytes()).hexdigest(),
        "task3_sha256": hashlib.sha256(CHECKPOINTS["task3_native"].read_bytes()).hexdigest(),
    }
    np.save(output / "public.npy", result)
    paths[1].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/upgrade"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    replay(args.cache, args.output, torch.device(args.device), args.batch_size)
