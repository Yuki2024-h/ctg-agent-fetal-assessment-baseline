"""Evaluate fit-only V6 experts on one split. Only aggregate outputs are published."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .fusion import context_predictor
from .hard import OUT
from .rank_experiment import calibration, digest
from .rank_scores import collect
from .refine import RESULTS, weights
from .research import CACHE, UPGRADE, Data

EXPERTS = (
    "hard",
    "hard_control",
    "hard_global",
    "native_rate",
    "native_rate_control",
    "completion",
    "completion_control",
    "motif_rank",
    "residual_rank",
    "residual_rank_control",
    "pulse_rank",
    "physiology",
    "activation_rank",
    "activation_all",
    "activation_rank_control",
    "cross_rank",
)


def load_new(d, full, names):
    prefix = "full" if full else "dev"
    models = {name: weights(OUT / f"{prefix}_{name}.pt") for name in names}
    if any(m["digest"] != d.digest for m in models.values()):
        raise ValueError("Different training set")
    return models


def score(d, idx, models):
    with np.load(CACHE) as src:
        first = src["tokens"][idx]
    detail = np.load(UPGRADE / "signal.npy", mmap_mode="r")
    tokens = np.concatenate([first, detail[idx]], axis=1)
    scores = {}
    for name, state in models.items():
        model = context_predictor(name, state)
        chunks = []
        for start in range(0, len(idx), 64):
            section = slice(start, start + 64)
            i = idx[section]
            chunks.append(model.logits(d.waves[i], d.x[i], tokens[section], d.phase[i]))
        values = np.concatenate(chunks).astype(float)
        if values.shape != (len(idx),) or not np.isfinite(values).all():
            raise ValueError(name)
        scores[name] = values
        print(name, flush=True)
    return scores


def extract(d, names, part, reuse=False):
    idx = d.ca if part == "cal" else d.test
    path = OUT / f"{part}.npz"
    if part not in ("cal", "test"):
        raise ValueError("Unknown split")
    if reuse and path.exists():
        with np.load(path) as src:
            if str(src["digest"]) != d.digest or not np.array_equal(
                src["indices"], idx
            ):
                raise ValueError("Different split")
            old = dict(src)
    elif part == "cal" and reuse:
        old = calibration(d)
    else:
        old = collect(d, idx, weights(RESULTS / "rank_study.pt")["dev"])
    new = [
        name
        for name in names
        if name not in old
        or str(old.get("sha_" + name)) != digest(OUT / f"dev_{name}.pt")
    ]
    if new:
        old.update(score(d, idx, load_new(d, False, new)))
    for name in new:
        old["sha_" + name] = digest(OUT / f"dev_{name}.pt")
    old.update(indices=idx, digest=d.digest)
    np.savez(path, **old)
    return old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Use existing local V5 or V6 development scores",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    extract(Data(), EXPERTS, "cal", args.reuse)
