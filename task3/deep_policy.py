"""Select orderings exclusively with grouped calibration folds, never binary thresholds."""

from __future__ import annotations

import numpy as np

from .chase_policy import fit
from .deep_ensemble import LAYERS, NEW
from .rank_policy import columns, ordering, predict


def routes(base):
    candidates = {
        "v6": (),
        "layers": LAYERS,
        "decoder": ("decoder",),
        "native_decoder": ("native", "decoder"),
        "sequence": ("sequence", "decoder", "contrast"),
        "adapt": ("domain7",),
        "uncertainty": ("uncertain7",),
        "nonlinear": ("kernel7",),
        "controls": ("domain7_control", "uncertain7_control"),
        "focused": ("decoder", "domain7", "uncertain7"),
        "all": NEW,
    }
    for title, extra in candidates.items():
        for rule in ("pair",) if title in ("controls", "v6") else ("pair", "strata"):
            yield (
                title + "_" + rule,
                {
                    "names": base + list(extra),
                    "average": True,
                    "correction": [0.0, 0.0],
                    "rule": rule,
                },
            )


def select(scores, base, y, a, g, low):
    candidates = dict(routes(base))
    preds = {k: np.empty(len(g)) for k in candidates}
    for j, fold in enumerate(
        np.array_split(np.random.default_rng(5).permutation(np.unique(g)), 5)
    ):
        valid = np.isin(g, fold)
        keep = ~valid
        cache = {}
        for key, recipe in candidates.items():
            x = columns(scores, recipe)
            fitted = fit(x[keep], y[keep], a[keep], low[keep], recipe, cache)
            preds[key][valid] = predict(x[valid], a[valid], fitted)
        print("Calibration fold", j + 1, flush=True)
    cv = {k: ordering(y, s, low) for k, s in preds.items()}
    choice = max(
        (k for k in cv if k not in ("v6_pair", "controls_pair")),
        key=lambda k: cv[k]["all"]["auroc"],
    )
    recipe = candidates[choice]
    return choice, cv, fit(columns(scores, recipe), y, a, low, recipe, {})
