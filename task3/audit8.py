"""Consolidate V8 training-only analyses, raw replays and uncertainty estimates."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .context8 import OUT, pairs
from .evaluation import metrics
from .horizon8 import Horizon
from .quiet_data import LEVEL, cutoff
from .rank_experiment import digest
from .refine import RESULTS, read, weights, write
from .research import CACHE, UPGRADE, Data
from .stack8 import aligned
from .upgrade import compare
from .verify8 import ARCHIVE
from .verify_quiet import true_at_budget
from .verify_rank import average_precision
from .verify_refinement import probabilities


def scores(y, p, n):
    return {
        **metrics(y, p),
        "ap": average_precision(y, p),
        "budget": n,
        "hits": true_at_budget(y, p, n),
    }


def difference(raw, stored):
    if not np.isfinite(stored).all() or raw.shape != stored.shape:
        raise ValueError("Invalid reference")
    diff = float(abs(raw - stored).max())
    mismatches = int(np.sum((raw >= 0.5) != (stored >= 0.5)))
    if diff > 1e-5 or mismatches:
        raise ValueError(f"Replay differs: {diff}, {mismatches} changed decisions")
    return {"max_abs_error": diff, "changed_decisions": mismatches}


def coverage_curve(y, single, paired, target):
    """Exact expected AUC if each homogeneous-label group independently has context."""

    def concordance(positive, negative):
        v = np.sort(negative[y == 0])
        p = positive[y == 1]
        # Midranks count ties as half an ordered pair.
        return float(
            np.mean(
                np.searchsorted(v, p, side="left") + np.searchsorted(v, p, side="right")
            )
            / (2 * len(v))
        )

    aa = concordance(single, single)
    bb = concordance(paired, paired)
    cross = concordance(single, paired) + concordance(paired, single)

    def expected(q):
        return (1 - q) ** 2 * aa + q * q * bb + q * (1 - q) * cross

    grid = np.arange(10001) / 10000.0
    ok = grid[expected(grid) >= target]
    return {
        "assumption": "Independent availability by overlap group, unrelated to outcome. Paired score if available, tangent otherwise.",
        "first_fraction_on_1bp_grid": float(ok[0]) if len(ok) else None,
        "expected_auc": {
            str(q): expected(q)
            for q in (0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99, 1)
        },
    }


def report(d):
    i = d.test
    y = d.y[i]
    g = d.groups[i]
    a = d.phase[i]
    v = d.x[i, LEVEL]
    threshold = cutoff(d)
    p = pairs(d, i)
    loc = aligned(i, p)
    if not np.all(y[loc[:, 0]] == y[loc[:, 1]]):
        raise ValueError("Inconsistent training labels")
    with np.load(CACHE) as data:
        ids = data["ids"][i].tolist()
    with np.load(OUT / "single_test.npz") as data:
        if not np.array_equal(data["indices"], i) or str(data["digest"]) != d.digest:
            raise ValueError("Stale features")
        x = data["x"]
    h = Horizon(weights(RESULTS / "horizon_eval.pt"))
    prior = h.prior.logits(x[:, :27], a, v)
    pred = {
        "public": np.load(UPGRADE / "public.npy")[i],
        "gate": expit(prior + 0.2),
        "distilled_stack": expit(h.raw(x, a, v) + 0.2),
        "soft_gate": np.load(OUT / "transfer.npy"),
    }
    expected = {
        "horizon": expit(h.logits(x, a, v) + 0.2),
        "transition": expit(
            prior + 0.5 * (np.load(OUT / "transition_eval.npy") - x[:, 25]) + 0.2
        ),
        "tangent": np.load(OUT / "tangent_eval.npy"),
    }
    models = {
        "horizon": read(OUT / "models.json"),
        "transition": read(OUT / "sequence_models.json"),
        "tangent": read(OUT / "tangent.json")["models"],
    }
    replays = {}
    for name, folder in (
        ("horizon", "replay"),
        ("transition", "sequence_replay"),
        ("tangent", "tangent_replay"),
    ):
        for tag, path in (
            ("eval", RESULTS / f"{name}_eval.pt"),
            ("full", RESULTS.parent.parent / f"checkpoints/task3_{name}.pt"),
        ):
            if digest(path) != models[name][tag]:
                raise ValueError("Model changed")
        pred[name] = probabilities(OUT / folder / "task3/classification.jsonl", ids)
        replays[name] = difference(pred[name], expected[name])
    with np.load(OUT / "pair_test.npz") as pairs_data:
        if (
            not np.array_equal(pairs_data["indices"], i)
            or str(pairs_data["digest"]) != d.digest
        ):
            raise ValueError("Stale pair predictions")
        for k in pairs_data.files:
            if k not in ("indices", "digest"):
                pred[k] = pairs_data[k]
    path = OUT / "context_replay.npz"
    if path.exists():
        with np.load(path) as data:
            if (
                not np.array_equal(data["indices"], i)
                or str(data["digest"]) != d.digest
            ):
                raise ValueError("Stale context replay")
            replays["pair_stack"] = difference(data["prob"], pred["pair_stack"])
    baseline = metrics(y, pred["public"])["auroc"]
    out: dict = {
        "scope": "Exploratory repeated development split of the public training data only. All paired results use extra input, not enabled for submission or counted as 20-minute scores.",
        "archive": digest(ARCHIVE),
        "models": models,
        "replays": replays,
        "seed": 18457,
        "cutoff": threshold,
        "n": {},
        "targets": {str(k): baseline * (1 + k / 100) for k in (5, 15)},
        "paired_groups": {
            k: len(pairs(d, j))
            for k, j in (("fit", d.tr), ("calibration", d.ca), ("holdout", i))
        },
        "pair_recipe": read(OUT / "pair_frozen.json"),
        "holdout": {k: {} for k in pred},
        "bootstrap": {"unit": "overlap group", "repeats": 500, "seed": 2027},
        "recheck": read(OUT / "recheck.json"),
        "coverage": coverage_curve(
            y, pred["tangent"], pred["pair_stack"], baseline * 1.05
        ),
    }
    budgets = read(RESULTS / "deep.json")["budgets"]
    for key, m in (
        ("all", np.ones(len(i), bool)),
        ("quiet", v <= threshold),
        ("early", a < 0),
        ("late", a > 0),
    ):
        out["n"][key] = {
            "windows": int(m.sum()),
            "positive": int(y[m].sum()),
            "groups": len(np.unique(g[m])),
        }
        for name, probs in pred.items():
            out["holdout"][name][key] = scores(y[m], probs[m], budgets[key]["k"])
    for name in (
        "public",
        "gate",
        "horizon",
        "transition",
        "tangent",
        "public_recent",
        "pair_stack",
    ):
        print(
            name, out["holdout"][name]["all"], out["holdout"][name]["quiet"], flush=True
        )
    for first, last in (
        ("public", "tangent"),
        ("gate", "tangent"),
        ("public", "pair_stack"),
        ("public_recent", "pair_stack"),
        ("public", "horizon"),
    ):
        delta = compare(y, pred[first], pred[last], g)
        out["bootstrap"][last + "_vs_" + first] = delta
        print(first, last, delta["auroc"], flush=True)
    write(RESULTS / "context8.json", out)
    screens = {
        k: read(OUT / f"{k}.json")
        for k in (
            "cal",
            "anchor",
            "continuous",
            "bridge",
            "single_frozen",
            "transfer",
            "transition",
            "kernel",
            "tangent",
            "posterior",
        )
    }
    write(RESULTS / "screens8.json", screens)


if __name__ == "__main__":
    report(Data())
