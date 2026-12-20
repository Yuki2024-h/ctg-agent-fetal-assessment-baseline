"""Training partition only. No competition manifest, serving endpoint or hidden data."""

from __future__ import annotations

import argparse

import numpy as np
from scipy.special import expit, logit

from .context8 import OUT, auc, matrix, pairs
from .continuous8 import descriptors, load
from .deep_maps import cache
from .outside import transform
from .refine import read, write
from .research import UPGRADE, Data
from .stack8 import aligned, cv, level1, optimize

# Freeze these feature families before reading holdout metrics.
CONTEXT = (
    "fusion_unique_0.1",
    "events_unique_0.1",
    "joint_unique_0.1",
    "native_unique_0.1",
    "native_concat_0.025",
    "native_seam_0.1",
    "fusion_tails_0.1",
    "joint_increments_0.1",
    "wave_unique_0.1",
)
ANCHOR = (
    "fusion_recent_0.025",
    "fusion_mild_0.025",
    "events_recent_0.025",
    "joint_mild_0.025",
    "native_mild_0.025",
    "fusion_end_0.025",
    "events_mid_0.025",
)
TRACE = ("both_30_0.1", "both_15_0.1", "trace_30_0.1", "trace_15_0.1")
SOURCES = {"context": CONTEXT, "anchor": ANCHOR, "continuous": TRACE}
MODES = (
    "two_logits",
    "time_slots",
    "combination",
    "regularized",
    "agreement",
    "recent",
)


def design(x, t, mode):
    early, late = x[:, 0], x[:, 1]
    if mode == "two_logits":
        return np.column_stack([early, late])
    if mode == "time_slots":
        return t
    if mode == "combination":
        return np.column_stack([early, late, t])
    if mode == "regularized":
        return np.column_stack([0.35 * early, 0.55 * late, t])
    if mode == "recent":
        return np.column_stack([0.25 * early, late, 0.6 * t])
    if mode == "agreement":
        e, l = early.mean(1), late.mean(1)
        diff = np.tanh(0.5 * (l - e))[:, None]
        return np.column_stack(
            [
                0.5 * early,
                0.7 * late,
                t,
                0.18 * diff * t,
                0.2 * diff * late,
                0.2 * diff * early,
            ]
        )
    raise ValueError(mode)


def freeze(d):
    with np.load(OUT / "single_cal.npz") as data:
        if str(data["digest"]) != d.digest or not np.array_equal(data["indices"], d.ca):
            raise ValueError("Stale single scores")
        p = pairs(d, d.ca)
        x = data["x"][aligned(d.ca, p)]
    parts = []
    for source, keys in SOURCES.items():
        with np.load(OUT / f"{source}_cal.npz") as data:
            if not np.array_equal(p, data["pairs"]):
                raise ValueError("Changed order")
            parts.extend([data[k] for k in keys])
    t = np.column_stack(parts)
    y = d.y[p[:, 0]]
    g = d.groups[p[:, 0]]
    scores = {}
    for mode in MODES:
        h = design(x, t, mode)
        for reg, z in cv(h, y, g):
            key = f"{mode}_{reg}"
            scores[key] = auc(y, z)
            print(key, scores[key], flush=True)
    choice = max(scores, key=lambda k: scores[k])
    mode, penalty = choice.rsplit("_", 1)
    beta = optimize(design(x, t, mode), y, float(penalty))
    write(
        OUT / "pair_frozen.json",
        {
            "choice": choice,
            "mode": mode,
            "penalty": float(penalty),
            "beta": beta.tolist(),
            "cv": scores,
            "sources": SOURCES,
            "digest": d.digest,
        },
    )


def export_weights(d, path):
    arrays = {}
    for source, keys in SOURCES.items():
        prefix = "" if source == "context" else source + "_"
        for key in keys:
            with np.load(OUT / f"{prefix}{key}.npz") as src:
                if str(src["digest"]) != d.digest:
                    raise ValueError("Changed data")
                for field in ("mu", "sd", "b"):
                    arrays[key + "_" + field] = src[field]
    np.savez_compressed(path, **arrays)


def predict_slots(d, maps, p, archive=None):
    all_p = np.vstack([pairs(d, j) for j in (d.tr, d.ca)] + [p])
    continuous = load(d, all_p)[-len(p) :]
    scores = {}
    for source, keys in SOURCES.items():
        for key in keys:
            kind, mode, _ = key.split("_")
            if source == "continuous":
                h = np.vstack(
                    [descriptors(m, int(mode)) for m in np.array_split(continuous, 40)]
                )
                if kind == "both":
                    h = np.column_stack([d.x[p].reshape(len(p), -1), h])
            else:
                h = matrix(d, maps, p, kind, mode if source == "context" else "unique")
            if archive is None:
                prefix = "" if source == "context" else source + "_"
                with np.load(OUT / f"{prefix}{key}.npz") as data:
                    if str(data["digest"]) != d.digest:
                        raise ValueError("Stale slot model")
                    mu, sd, b = (data[k] for k in ("mu", "sd", "b"))
            else:
                mu, sd, b = (archive[key + "_" + k] for k in ("mu", "sd", "b"))
            scores[key] = transform(h, mu, sd) @ b[:-1] + b[-1]
            del h
    return scores


def repeat(z, ix):
    r = np.empty(ix.size)
    r[ix] = z[:, None]
    return r


def evaluate(d):
    recipe = read(OUT / "pair_frozen.json")
    if recipe["digest"] != d.digest or recipe["sources"] != {
        k: list(v) for k, v in SOURCES.items()
    }:
        raise ValueError("Refit required")
    maps = cache(d)
    p = pairs(d, d.test)
    ix = aligned(d.test, p)
    x = level1(d, "test", maps)
    np.savez(OUT / "single_test.npz", x=x, indices=d.test, digest=d.digest)
    t = predict_slots(d, maps, p)
    z = (
        design(x[ix], np.column_stack(list(t.values())), recipe["mode"])
        @ recipe["beta"]
    )
    prior = logit(np.load(UPGRADE / "public.npy")[d.test].clip(1e-7, 1 - 1e-7))[ix]
    candidates = {
        "public_early": prior[:, 0],
        "public_late": prior[:, 1],
        "public_mean": prior.mean(1),
        "public_recent": prior @ np.asarray([0.2, 0.8]),
        "concat": t["native_concat_0.025"],
        "unique": t["fusion_unique_0.1"],
        "recent": t["fusion_recent_0.025"],
        "continuous": t["both_30_0.1"],
        "context_mean": np.column_stack(list(t.values())).mean(1),
        "pair_stack": z,
    }
    out = {}
    for key, v in candidates.items():
        shift = 0 if key.startswith("public") else 0.2
        out[key] = expit(repeat(v, ix) + shift)
        print(key, auc(d.y[d.test], repeat(v, ix)), flush=True)
    np.savez(OUT / "pair_test.npz", indices=d.test, digest=d.digest, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    (evaluate if args.evaluate else freeze)(Data())
