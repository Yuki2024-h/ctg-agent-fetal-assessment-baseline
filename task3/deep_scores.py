"""Build V7 development scores from fixed, group-separated inputs."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .deep_ensemble import NEW, Heads
from .deep_maps import OUT, cache
from .hard import OUT as V6
from .rank_experiment import digest
from .refine import RESULTS, read, weights
from .research import Data


def models(d, full):
    prefix = "full" if full else "dev"
    states = {n: weights(OUT / f"{prefix}_{n}.pt") for n in NEW}
    if any(d.digest != s["digest"] for s in states.values()):
        raise ValueError("Expert trained with different waveforms")
    path = (
        RESULTS.parent.parent / "checkpoints/task3_pooled.pt"
        if full
        else RESULTS / "pooled_eval.pt"
    )
    key = "full" if full else "eval"
    if digest(path) != read(RESULTS / "pool.json")["models"][key]:
        raise ValueError("Changed pooled model")
    states["pool"] = weights(path)["extension"]["experts"]["cross_rank"]["pooled"]
    return states


def hashes():
    return {name: digest(OUT / f"dev_{name}.pt") for name in NEW}


def produce(d, data, part):
    idx = d.ca if part == "cal" else d.test
    heads = Heads(models(d, False))
    values = {k: [] for k in heads.names}
    for start in range(0, len(idx), 64):
        ix = idx[start : start + 64]
        block = heads.scores(data[ix], d.x[ix], d.phase[ix])
        for name, v in block.items():
            if v.shape != (len(ix),) or not np.isfinite(v).all():
                raise ValueError(name)
            values[name].append(v.astype(float))
    scores: dict = {k: np.concatenate(v) for k, v in values.items()}
    np.savez(
        OUT / f"{part}.npz",
        indices=idx,
        digest=d.digest,
        sha=list(hashes().values()),
        **scores,
    )
    print("Finished", part, len(idx), flush=True)


def base_path(d, part, idx):
    from .chase_scores import score
    from .rank_scores import collect

    cached = V6 / f"{part}.npz"
    if cached.exists():
        return cached
    path = OUT / f"base_{part}.npz"
    if not path.exists():
        base = collect(d, idx, weights(RESULTS / "rank_study.pt")["dev"])
        states = weights(RESULTS / "chase_study.pt")["dev"]
        base.update(
            score(
                d,
                idx,
                {k: states[k] for k in ("activation_rank_control", "cross_rank")},
            )
        )
        np.savez(path, indices=idx, digest=d.digest, **base)
    return path


def get(d, part):
    idx = d.ca if part == "cal" else d.test
    with np.load(OUT / f"{part}.npz") as new, np.load(base_path(d, part, idx)) as old:
        for src in (new, old):
            if str(src["digest"]) != d.digest or not np.array_equal(
                src["indices"], idx
            ):
                raise ValueError("Data changed")
        if list(new["sha"]) != list(hashes().values()):
            raise ValueError("Expert changed after scoring")
        return {**dict(old), **dict(new)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("cal", "test", "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(2)
    d = Data()
    del d.tokens, d.waves
    maps = cache(d)
    for split in ("cal", "test") if args.part == "both" else (args.part,):
        produce(d, maps, split)
