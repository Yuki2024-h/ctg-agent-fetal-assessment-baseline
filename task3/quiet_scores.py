"""Compute development scores for the low-variability study, separate from fitting."""

from __future__ import annotations

import numpy as np
import torch

from . import latent, mil, specialist
from .quiet_data import LEVEL, OUT, cutoff
from .refine import RESULTS, forward, read, weights
from .research import CACHE, UPGRADE, Data

MODELS = {
    "mil": mil.Predictor,
    "latent": latent.Predictor,
    "specialist": specialist.Predictor,
    "simple": specialist.Predictor,
}


def load(d, full):
    prefix = "full" if full else "dev"
    models = {k: weights(OUT / f"{prefix}_{k}.pt") for k in MODELS}
    for name in ("mil", "latent"):
        models[name + "_control"] = weights(OUT / f"{prefix}_{name}_control.pt")
    cut = cutoff(d)
    if any(
        s["digest"] != d.digest or s.get("cut", s.get("cutoff")) != cut for s in models.values()
    ):
        raise ValueError("Incompatible training data or low-variability definition")
    return models


def collect(d, ids):
    base = weights(RESULTS / "hybrid_eval.pt")
    archive = weights(RESULTS / "ablation.pt")
    if (
        d.task2 != base["extension"]["task2_sha256"]
        or d.digest != read(UPGRADE / "reference.json")["wave_sha256"]
    ):
        raise ValueError("Reference cache differs from the training data")
    scores = forward(d, ids, base, archive["dev"], control_state=archive["control"])
    pending = load(d, False)
    with np.load(CACHE) as src:
        first = src["tokens"]
    detail = np.load(UPGRADE / "signal.npy", mmap_mode="r")
    for name, state in pending.items():
        model = MODELS[name.split("_")[0]](state)
        output = []
        for start in range(0, len(ids), 96):
            i = ids[start : start + 96]
            tokens = np.concatenate([first[i], detail[i]], axis=1)
            output.append(model.logits(d.waves[i], d.x[i], tokens, d.phase[i]))
        scores[name] = np.concatenate(output).astype(float)
        if not np.isfinite(scores[name]).all():
            raise ValueError(f"Invalid predictions from {name}")
    return scores


if __name__ == "__main__":
    torch.set_num_threads(2)
    d = Data()
    np.savez(OUT / "cal.npz", **collect(d, d.ca), indices=d.ca, quiet=d.x[d.ca, LEVEL] <= cutoff(d))
