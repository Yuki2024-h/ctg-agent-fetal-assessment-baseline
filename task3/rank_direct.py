"""Fit a secondary, post-selection version of the same phase ranker without shifts."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .quiet_data import LEVEL
from .rank_experiment import calibration
from .rank_policy import columns, ordering, pairwise, predict
from .rank_scores import OUT
from .refine import HERE, RESULTS, read, weights, write
from .research import Data
from .train import save_checkpoint

DIRECT = HERE.parent / "checkpoints/task3_rank_direct.json"


def direct_state(model, recipe):
    """Reuse the frozen networks, changing only their view and rank coefficients."""
    if model["branches"] != recipe["names"] or recipe["average"]:
        raise ValueError("Incompatible single-view ranker")
    extension = model["extension"]
    plain = {name: {**state, "radius": 0} for name, state in extension["experts"].items()}
    return {
        **model,
        "extension": {**extension, "experts": plain},
        "blend": recipe["blend"],
        "phase_blend": recipe["phase_blend"],
        "correction": recipe["correction"],
    }


def fit(d):
    report = read(OUT / "frozen.json")
    if report["choice"] != "phase_rank":
        raise ValueError("This comparison requires the phase ranker")
    info: dict[str, object] = {
        "status": "Exploratory. Chosen after inspecting ablations on a reused holdout. No new thresholds."
    }
    recipe = {**report["recipe"], "average": False}
    i = d.ca
    y, g, a = d.y[i], d.groups[i], d.phase[i]
    x = columns(calibration(d), recipe)

    def refit(mask):
        beta, delta = pairwise(x[mask], y[mask], a[mask], True)
        if delta is None:
            raise ValueError("Expected phase deviations")
        return {**recipe, "blend": beta.tolist(), "phase_blend": delta.tolist()}

    oof = np.empty(len(y))
    for fold in np.array_split(np.random.default_rng(5).permutation(np.unique(g)), 5):
        keep = np.isin(g, fold)
        oof[keep] = predict(x[keep], a[keep], refit(~keep))
    info["cv"] = ordering(y, oof, d.x[i, LEVEL] <= report["cutoff"])
    info["recipe"] = refit(np.ones(len(y), bool))
    write(OUT / "direct.json", info)
    print(info["cv"], flush=True)


def export(published):
    folder = RESULTS if published else OUT
    recipe = read(DIRECT if published else folder / "direct.json")["recipe"]
    model = direct_state(weights(folder / "rank_eval.pt"), recipe)
    OUT.mkdir(parents=True, exist_ok=True)
    print(save_checkpoint(OUT / "direct_eval.pt", model), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Rebuild from published weights only")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.export:
        fit(Data())
    export(args.export)
