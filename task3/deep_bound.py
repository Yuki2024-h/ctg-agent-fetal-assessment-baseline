"""Upper bounds for fixed nonnegative blends of six frozen score vectors.

This is a retrospective diagnostic. No fitted combination, per-example oracle
or transformed score is returned to a predictor.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

from .deep_maps import OUT
from .deep_scores import get
from .evaluation import metrics
from .rank_policy import columns, predict
from .refine import RESULTS, read, write
from .research import CACHE, UPGRADE, Data
from .verify_refinement import probabilities


def inversion_bits(y, s):
    positive = s[y == 1]
    negative = s[y == 0]
    bits = bytearray()
    for start in range(0, len(positive), 128):
        # Ignore near-ties to keep the numerical bound conservative.
        bad = positive[start : start + 128, None] < negative[None, :] - 1e-10
        bits.extend(np.packbits(bad).tobytes())
    return int.from_bytes(bits, "little")


def bound(y, scores):
    """Enumerate weight orders, not weight values.

    For each order the blended pair margin equals a sum of prefix margins
    multiplied by successive weight differences. At least one difference is
    positive. Strict losses on every prefix cannot be repaired in this order.
    """
    y = np.asarray(y)
    x = np.asarray(scores, dtype=np.float64)
    if (
        x.ndim != 2
        or not 1 <= x.shape[1] <= 6
        or len(x) != len(y)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid scores")
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Two binary classes required")
    width = x.shape[1]
    n = int((y == 1).sum()) * int((y == 0).sum())
    bits = {}
    for mask in range(1, 1 << width):
        keep = [i for i in range(width) if mask & (1 << i)]
        bits[mask] = inversion_bits(y, x[:, keep].sum(1))
    minimum = n
    for order in permutations(range(width)):
        mask = 0
        wrong = -1
        for i in order:
            mask |= 1 << i
            wrong &= bits[mask]
        minimum = min(minimum, wrong.bit_count())
    return {
        "pairs": n,
        "minimum_forced_errors": minimum,
        "auc_upper_bound": 1 - minimum / n,
    }


def run(d):
    ids = d.test
    y = d.y[ids]
    with np.load(CACHE) as src:
        identifiers = src["ids"][ids].tolist()
    data = {
        name: probabilities(OUT / path / "task3/classification.jsonl", identifiers)
        for name, path in (("joint", "joint"), ("future", "future"), ("deep", "replay"))
    }
    scores = get(d, "test")
    report = read(RESULTS / "deep.json")
    for name, filename in (("chase", "chase.json"), ("pooled", "pool.json")):
        recipe = read(RESULTS / filename)["recipe"]
        margin = predict(columns(scores, recipe), d.phase[ids], recipe)
        data[name] = expit(margin + report["operating_points"]["balanced"])
    data["public"] = np.load(UPGRADE / "public.npy")[ids]
    for name, s in data.items():
        if name in ("joint", "future"):
            reference = read(RESULTS / f"{name}.json")["holdout"]["all"]
        else:
            reference = report["holdout"]["balanced" if name == "deep" else name]["all"]
        np.testing.assert_allclose(
            metrics(y, s)["auroc"], reference["auroc"], atol=1e-6, rtol=0
        )
    x = np.column_stack(list(data.values()))
    if x.min() <= 0 or x.max() >= 1:
        raise ValueError("Expected non-saturated model probabilities")
    common = -1
    for s in x[:, :5].T:
        common &= inversion_bits(y, s)
    n = int((y == 1).sum()) * int((y == 0).sum())
    out = {
        "scope": "Reused holdout. One global nonnegative nonzero weight vector for all windows. A separate bound for each score transform. No claim about new models or conditional blends.",
        "models": list(data),
        "target": report["goals"]["5"]["auroc"],
        "five_without_public": {
            "common_errors": common.bit_count(),
            "auc_upper_bound": 1 - common.bit_count() / n,
        },
    }
    for name, values in (
        ("probability", x),
        ("logit", logit(x)),
        ("rank", rankdata(x, axis=0) / len(x)),
    ):
        out[name] = bound(y, values)
        print(name, out[name], flush=True)
    write(OUT / "bound.json", out)


if __name__ == "__main__":
    run(Data())
