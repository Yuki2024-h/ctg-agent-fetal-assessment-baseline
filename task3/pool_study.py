"""Compare one post-selection extension of the frozen deep ranker."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit

from .coupling import pooled_score, summary, train
from .cross_rank import prepare
from .evaluation import metrics
from .hard import OUT
from .quiet_data import LEVEL
from .rank_policy import columns, pairwise, predict
from .refine import read, weights, write
from .research import UPGRADE, Data
from .train import save_checkpoint
from .upgrade import compare
from .verify_quiet import true_at_budget
from .verify_rank import average_precision


def pack(ancestor, state, recipe):
    """Combine the two final scalar experts in the shared forward pass."""
    if (
        recipe["names"] != ancestor["branches"] + ["pool"]
        or recipe["names"][-2] != "cross_rank"
    ):
        raise ValueError("Expected frozen joint ranking branch last")
    cross = ancestor["extension"]["experts"]["cross_rank"]
    if state["encoders"] != cross["encoders"]:
        raise ValueError("Encoder mismatch")
    w, v = recipe["blend"], recipe["phase_blend"]
    cross["pooled"] = {**state, "common": w[-3:-1], "phase": v[-3:-1]}
    ancestor["blend"] = [*w[:-3], 1.0, w[-1]]
    ancestor["phase_blend"] = [*v[:-3], 0.0, v[-1]]
    return ancestor


def audit(info, d, p):
    info["scope"] = (
        "Exploratory extension after V6 evaluation. Coupling comparisons on calibration only. The pooled model uses the same development holdout as V6."
    )
    idx = d.test
    baseline = np.load(UPGRADE / "public.npy")[idx]
    low = d.x[idx, LEVEL] <= read(OUT / "chase.json")["cutoff"]
    for part, m in (("all", np.ones(len(idx), bool)), ("quiet", low)):
        table = info["holdout"][part]
        table["vs_public"] = compare(d.y[idx][m], baseline[m], p[m], d.groups[idx][m])
        base = metrics(d.y[idx][m], baseline[m])["auroc"]
        table["relative_inversion_reduction_pct"] = (
            100 * (table["auroc"] - base) / (1 - base)
        )


def study(d):
    old = read(OUT / "chase.json")
    info = read(OUT / "coupling.json")
    cv = info["means_and_scales"]["stacked"]
    ref = old["cv"][old["choice"]]
    if (
        cv["all"]["auroc"] - ref["all"]["auroc"] < 0.0005
        or cv["quiet"]["auroc"] < ref["quiet"]["auroc"]
    ):
        raise ValueError("No calibration gain")
    enc = prepare(d)
    state = weights(OUT / "dev_pool.pt")

    def inputs(idx, part):
        values = np.concatenate(
            [
                pooled_score(enc[j], d.x[j], d.phase[j], state)
                for j in np.array_split(idx, 50)
            ]
        )
        with np.load(OUT / f"{part}.npz") as src:
            np.testing.assert_array_equal(idx, src["indices"])
            return np.column_stack([columns(src, old["recipe"]), values])

    beta, dev = pairwise(inputs(d.ca, "cal"), d.y[d.ca], d.phase[d.ca], True)
    if dev is None:
        raise ValueError("Expected phase-specific weights")
    recipe = {
        **old["recipe"],
        "names": old["recipe"]["names"] + ["pool"],
        "blend": beta.tolist(),
        "phase_blend": dev.tolist(),
    }
    info["recipe"] = recipe
    info["release_rule"] = (
        "Exploratory. Require AUROC growth of 0.0005 overall and no loss in quiet AUROC or either fixed budget vs the selected V6 model."
    )
    write(OUT / "pool_frozen.json", info)
    idx = d.test
    z = predict(inputs(idx, "test"), d.phase[idx], recipe)
    p = expit(z + old["operating_points"]["balanced"])
    y = d.y[idx]
    previous = np.load(OUT / "balanced.npy")
    info["holdout"] = {}
    promote = True
    for part, m in (
        ("all", np.ones(len(y), bool)),
        ("quiet", d.x[idx, LEVEL] <= old["cutoff"]),
    ):
        b = old["budgets"][part]
        hits = true_at_budget(y[m], p[m], b["k"])
        score = metrics(y[m], p[m])
        gain = score["auroc"] - old["holdout"]["balanced"][part]["auroc"]
        promote = (
            promote
            and gain >= (0.0005 if part == "all" else 0.0)
            and hits >= b["true_positives"]["balanced"]
        )
        info["holdout"][part] = {
            **score,
            "ap": average_precision(y[m], p[m]),
            "k": b["k"],
            "hits": hits,
            "vs_chase": compare(y[m], previous[m], p[m], d.groups[idx][m]),
        }
        print(part, score, hits, flush=True)
    info["promote"] = bool(promote)
    np.save(OUT / "pool.npy", p)
    info["models"] = {
        "eval": save_checkpoint(
            OUT / "pooled_eval.pt", pack(weights(OUT / "chase_eval.pt"), state, recipe)
        )
    }
    raw = np.vstack(
        [
            np.column_stack([d.x[j], summary(enc[j])])
            for j in np.array_split(np.arange(len(d.y)), 190)
        ]
    )
    full = train(raw, d.y, d.phase)
    info["models"]["full"] = save_checkpoint(
        OUT / "task3_pooled.pt", pack(weights(OUT / "task3_chase.pt"), full, recipe)
    )
    audit(info, d, p)
    write(OUT / "pool.json", info)


if __name__ == "__main__":
    torch.set_num_threads(2)
    study(Data())
