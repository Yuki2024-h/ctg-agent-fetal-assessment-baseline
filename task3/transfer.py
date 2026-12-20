"""Calibration-only transfer study using disjoint public Task 4 training references."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.io import load_fetal_fhr
from ctg_baseline.tools import Task2Tool, Task3Tool, fill_fhr

from .cadence import phase
from .data import fingerprints, group_windows
from .evaluation import metrics
from .features import extract
from .fusion import segment, standardized
from .hard import OUT, descriptors, global_design, global_fit
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data
from .selection import select_signal


def additional(root, waves):
    seen = {key for w in waves for key in fingerprints(w) if key}
    samples = []
    labels = []
    keys = []
    with (root / "task4/manifests/train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            source = load_fetal_fhr(root / row["fetal_path"])
            parts = fingerprints(source)
            if not any(k in seen for k in parts):
                samples.append(source)
                labels.append(int(row["risk_label"]))
                keys.append(parts)
    return np.stack(samples), np.array(labels), group_windows(keys)


@torch.inference_mode()
def encode(x):
    device = torch.device("cpu")
    encoder = Task2Tool(device).model
    native = Task3Tool(device, CHECKPOINTS["task3_native"]).model
    raw = []
    public = []
    for j in np.array_split(np.arange(len(x)), 1 + len(x) // 32):
        filled = np.stack([fill_fhr(w)[0] for w in x[j]])
        probs = segment(encoder, filled)
        p = native(torch.from_numpy(standardized(filled)[:, None]), probs)
        public.extend(p.flatten().numpy())
        values = []
        tokens = []
        for w, t in zip(x[j], probs.numpy(), strict=True):
            a, b = extract(w, None)
            f, s = select_signal(w, t)
            values.append(list(a.values()) + list(f.values()))
            tokens.append(np.concatenate([b, s]))
        raw.append(descriptors(np.asarray(values, dtype=np.float32), np.stack(tokens)))
    return np.vstack(raw), np.asarray(public)


def study(d, root):
    if root is not None:
        x, y, g = additional(root, d.waves)
    else:
        with np.load(OUT / "domain.npz") as z:
            x, y, g = z["x"], z["y"], z["groups"]
        seen = {key for w in d.waves for key in fingerprints(w) if key}
        if any(key in seen for w in x for key in fingerprints(w) if key):
            raise ValueError("Overlapping transfer source")
    if len(np.unique(g)) != len(y):
        raise ValueError("Review repeated transfer groups")
    source, public = encode(x)
    alignment = phase(x)
    print(
        "Additional source",
        len(source),
        "public AUROC",
        metrics(y, public)["auroc"],
        flush=True,
    )

    def build(idx):
        return np.vstack(
            [
                descriptors(d.x[i], d.tokens[i])
                for i in np.array_split(idx, 1 + len(idx) // 96)
            ]
        )

    left = build(d.tr)
    valid = build(d.ca)
    lo, mid, hi = np.percentile(left, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, (hi - lo) * 0.5, 1.0)
    cut = cutoff(d)
    report = {
        "definition": "Training-only Task 4 reference FHR, filtered against all Task 3 full and half waveforms. Transfer assessed only on Task 3 calibration.",
        "additional": len(y),
        "grid_detected": int((alignment != 0).sum()),
        "additional_positive": int(y.sum()),
        "public_on_additional": metrics(y, public),
    }
    train, extra, cal = [transform(v, mid, scale) for v in (left, source, valid)]
    for tag, size in (
        ("target_only", 0),
        ("shared", len(y)),
        ("private_offset", len(y)),
    ):
        h = np.vstack([train, extra[:size]])
        a = np.r_[d.phase[d.tr], alignment[:size]]
        truth = np.r_[d.y[d.tr], y[:size]]
        low = np.r_[left[:, LEVEL], source[:size, LEVEL]] <= cut
        test = cal
        if tag == "private_offset":
            private = np.zeros_like(h)
            private[len(train) :] = h[len(train) :]
            h = np.column_stack(
                [h, private, 5 * (np.arange(len(h)) >= len(train))]
            ).astype(np.float32)
            test = np.column_stack(
                [cal, np.zeros_like(cal), np.zeros(len(cal))]
            ).astype(np.float32)
        beta = global_fit(h, truth, a, low)
        z = global_design(test, d.phase[d.ca]) @ beta
        q = valid[:, LEVEL] <= cut
        report[tag] = {
            key: metrics(d.y[d.ca][m], expit(z[m]))["auroc"]
            for key, m in (("all", np.ones(len(z), bool)), ("quiet", q))
        }
        print(tag, report[tag], flush=True)
    write(OUT / "transfer.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--local-cache", action="store_true")
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    args = parser.parse_args()
    study(Data(), None if args.local_cache else args.input_root)
