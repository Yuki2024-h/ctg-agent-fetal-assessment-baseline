"""Learn an observation horizon by placing different priors on successive slots."""

from __future__ import annotations

import numpy as np

from .context8 import OUT, auc, fit, matrix, pairs
from .deep_maps import cache
from .domain7 import center
from .outside import transform
from .refine import write
from .research import Data

PRIOR = {
    "mild": (0.50, 0.8, 1.0),
    "recent": (0.2, 0.55, 1.0),
    "end": (0.1, 0.25, 1.0),
    "flat": (1.0, 1.0, 1.0),
    "mid": (0.35, 1.0, 0.65),
}


def weights(width, prior):
    a, b, c = PRIOR[prior]
    # Handcrafted descriptors see two slots. Encoder means and scales see one.
    return np.r_[
        np.repeat([(a + b) * 0.5, (b + c) * 0.5], 339),
        np.tile([a, b, c], (width - 678) // 3),
    ].astype(np.float32)


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    maps = cache(d)
    tr, ca = [pairs(d, ix) for ix in (d.tr, d.ca)]
    results = {}
    preds = {}
    for kind in ("fusion", "native", "joint", "events"):
        raw = matrix(d, maps, tr, kind, "unique")
        mu, sd = center(raw)
        train = transform(raw, mu, sd)
        del raw
        val = transform(matrix(d, maps, ca, kind, "unique"), mu, sd)
        for name in PRIOR:
            w = weights(train.shape[1], name)
            for reg in (0.025, 0.10):
                key = f"{kind}_{name}_{reg}"
                beta = fit(train * w, d.y[tr[:, 0]], reg)
                b = np.r_[beta[:-1] * w, beta[-1]]
                preds[key] = val @ b[:-1] + b[-1]
                results[key] = auc(d.y[ca[:, 0]], preds[key])
                print(key, results[key], flush=True)
                np.savez(OUT / f"anchor_{key}.npz", mu=mu, sd=sd, b=b, digest=d.digest)
        write(OUT / "anchor.json", results)
        np.savez(OUT / "anchor_cal.npz", pairs=ca, **preds)


if __name__ == "__main__":
    run(Data())
