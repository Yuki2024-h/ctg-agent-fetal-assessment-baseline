"""Research-only paired-view reference. Never imported by the submission model."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .coupling import train
from .deep_maps import OUT, cache
from .deep_readout import describe
from .evaluation import metrics
from .hard import global_design
from .label_process import ordered_pairs
from .outside import transform
from .refine import write
from .research import Data


def reference(d, maps, pairs, kind):
    def descriptors(i):
        return describe(maps[i], d.x[i], kind)

    # Do not add phase interactions. The two groups of columns have fixed roles.
    return np.vstack(
        [
            descriptors(j.ravel()).reshape(len(j), -1)
            for j in np.array_split(pairs, 1 + len(pairs) // 48)
        ]
    )


def run(d):
    maps = cache(d)
    train_pairs = ordered_pairs(d, d.tr)
    report: dict[str, object] = {
        "scope": "Two complete overlapping views per source group for diagnosis only. Excluded from Task 3 predictions."
    }
    for kind in ("native", "decoder", "joint"):
        h = reference(d, maps, train_pairs, kind)
        model = train(h, d.y[train_pairs[:, 0]], np.zeros(len(h), np.float32))
        del h
        center, scale, beta = (model[k].numpy() for k in ("center", "scale", "beta"))
        result = {}
        for tag, ix in (("calibration", d.ca), ("holdout", d.test)):
            pairs = ordered_pairs(d, ix)
            raw = reference(d, maps, pairs, kind)
            z = (
                global_design(
                    transform(raw, center, scale), np.zeros(len(raw), np.float32)
                )
                @ beta
            )
            result[tag] = {
                "groups": len(pairs),
                "auroc": metrics(d.y[pairs[:, 0]], expit(z))["auroc"],
            }
        print(kind, result, flush=True)
        report[kind] = result
    write(OUT / "paired_diagnostic.json", report)


if __name__ == "__main__":
    run(Data())
