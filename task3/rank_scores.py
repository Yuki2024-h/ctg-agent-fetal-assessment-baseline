"""Build candidate scores from fit-only checkpoints, preserving single-window isolation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .fusion import context_predictor
from .quiet_policy import ROUTES
from .refine import RESULTS, forward, read, weights
from .research import CACHE, UPGRADE, Data

OUT = Path("runs/task3/rank")
OLD = ROUTES["controls"][0]
MAIN = ("label_process", "outside", "scales", "trigger")
CONTROLS = tuple(f"{name}_control" for name in MAIN)
NEW = MAIN + CONTROLS
SHIFTED = (
    "mil_control",
    "latent_control",
    "label_process",
    "label_process_control",
    "scales",
    "scales_control",
)


def dev_hashes():
    return {k: hashlib.sha256((OUT / f"dev_{k}.pt").read_bytes()).hexdigest() for k in NEW}


def load_new(d, full):
    prefix = "full" if full else "dev"
    models = {name: weights(OUT / f"{prefix}_{name}.pt") for name in NEW}
    if any(m["digest"] != d.digest for m in models.values()):
        raise ValueError("Trained experts do not match the development data")
    return models


def experts(full):
    old = weights(RESULTS / "ablation.pt")
    previous = weights(RESULTS / "quiet_study.pt")["full" if full else "eval"]
    return old["full" if full else "dev"], {name: previous[name] for name in OLD[-2:]}


def collect(d, idx, new):
    old, previous = experts(False)
    base = weights(RESULTS / "hybrid_eval.pt")
    if (
        d.task2 != base["extension"]["task2_sha256"]
        or d.digest != read(UPGRADE / "reference.json")["wave_sha256"]
    ):
        raise ValueError("Changed upstream inputs")
    scores = forward(d, idx, base, old, control_state=weights(RESULTS / "ablation.pt")["control"])
    print("Base scores complete", len(idx), flush=True)
    with np.load(CACHE) as src:
        first = src["tokens"][idx]
    detail = np.load(UPGRADE / "signal.npy", mmap_mode="r")
    tokens = np.concatenate([first, detail[idx]], axis=1)
    for name, state in {**previous, **new}.items():
        for radius in (0, 2) if name in SHIFTED else (0,):
            model = context_predictor(name, {**state, "radius": radius})
            key = name + ("_avg" if radius else "")
            parts = []
            for start in range(0, len(idx), 96):
                section = slice(start, start + 96)
                i = idx[section]
                parts.append(model.logits(d.waves[i], d.x[i], tokens[section], d.phase[i]))
            scores[key] = np.concatenate(parts).astype(float)
            if scores[key].shape != (len(idx),) or not np.isfinite(scores[key]).all():
                raise ValueError(f"Invalid scores from {key}")
            print(key, flush=True)
    return scores


if __name__ == "__main__":
    torch.set_num_threads(2)
    d = Data()
    dev = load_new(d, False)
    scores = collect(d, d.ca, dev)
    np.savez(
        OUT / "cal.npz",
        **scores,
        indices=d.ca,
        digest=d.digest,
        checkpoints=list(dev_hashes().values()),
    )
