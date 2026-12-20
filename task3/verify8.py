"""Replay V8 on the fixed internal holdout of the authorized training partition."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.special import expit

from .context8 import OUT, pairs
from .deep_maps import cache
from .ensemble import RiskModel
from .evaluation import metrics
from .horizon8 import Horizon
from .rank_experiment import digest
from .refine import RESULTS, read
from .research import Data
from .stack8 import aligned
from .study8 import SOURCES, design, export_weights, predict_slots, repeat
from .verify_refinement import validate

ARCHIVE = RESULTS / "context8_readouts.npz"


class Capture(Horizon):
    """Record the frozen first-level outputs during a local training-set audit."""

    def logits(self, values, a, variability):
        self.current = values
        return super().logits(values, a, variability)


def collect(d):
    from .refine import weights

    path = RESULTS / "horizon_eval.pt"
    model = RiskModel(path)
    collector = Capture(weights(path))
    model.gate = collector
    rows = []
    for j in np.array_split(d.test, 165):
        model.predict(d.waves[j])
        rows.append(collector.current)
    return np.vstack(rows)


def context(d, prepare=False):
    # The only accepted indices come from the standard training cache split.
    i = d.test
    p = pairs(d, i)
    loc = aligned(i, p)
    if prepare:
        export_weights(d, ARCHIVE)
        recipe = read(OUT / "pair_frozen.json")
        with np.load(OUT / "single_test.npz") as data:
            if str(data["digest"]) != d.digest or not np.array_equal(
                data["indices"], i
            ):
                raise ValueError("Stale single-record logits")
            x = data["x"]
    else:
        report = read(RESULTS / "context8.json")
        if digest(ARCHIVE) != report["archive"]:
            raise ValueError("Changed readout weights")
        recipe = report["pair_recipe"]
        x = collect(d)
    if (
        recipe["sources"] != {k: list(v) for k, v in SOURCES.items()}
        or recipe["digest"] != d.digest
    ):
        raise ValueError("Different training set or feature order")
    with np.load(ARCHIVE, allow_pickle=False) as data:
        t = predict_slots(d, cache(d), p, data)
    z = (
        design(x[loc], np.column_stack(list(t.values())), recipe["mode"])
        @ recipe["beta"]
    )
    prob = expit(repeat(z, loc) + 0.2)
    if prepare:
        with np.load(OUT / "pair_test.npz") as data:
            np.testing.assert_allclose(prob, data["pair_stack"], atol=1e-10, rtol=0)
        print("Repacked context weights verified", digest(ARCHIVE), flush=True)
    else:
        np.savez(OUT / "context_replay.npz", prob=prob, indices=i, digest=d.digest)
        validate(
            d.y[i],
            prob,
            read(RESULTS / "context8.json")["holdout"]["pair_stack"]["all"],
        )
    print("Training only, paired", metrics(d.y[i], prob), flush=True)


def single(d, name):
    report = read(RESULTS / "context8.json")
    path = RESULTS / f"{name}_eval.pt"
    if digest(path) != report["models"][name]["eval"]:
        raise ValueError("Changed checkpoint")
    model = RiskModel(path)
    predictions = []
    for j in np.array_split(d.test, 165):
        predictions.extend(v["risk_probability"] for v in model.predict(d.waves[j]))
    outcome = validate(
        d.y[d.test], np.array(predictions), report["holdout"][name]["all"]
    )
    print("Single window", name, outcome, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("horizon", "transition", "tangent", "context", "pack")
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode in ("context", "pack"):
        context(Data(), args.mode == "pack")
    else:
        single(Data(), args.mode)
