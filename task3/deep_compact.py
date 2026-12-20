"""Package the direct readout and audit V7 follow-ups on the reused split."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .deep_experiment import make_manifest
from .deep_maps import OUT
from .evaluation import metrics
from .predict import predict_manifest
from .quiet_data import LEVEL
from .rank_experiment import digest
from .refine import RESULTS, read, weights, write
from .research import CACHE, UPGRADE, Data
from .train import save_checkpoint
from .upgrade import compare
from .verify_quiet import true_at_budget
from .verify_rank import average_precision
from .verify_refinement import probabilities, validate


def package(d):
    hashes = {}
    for tag, filename in (("eval", "joint_eval.pt"), ("full", "task3_joint.pt")):
        full = tag == "full"
        prior = weights(OUT / ("task3_deep.pt" if full else "deep_eval.pt"))
        head = weights(OUT / ("full_joint.pt" if full else "dev_joint.pt"))
        if head["digest"] != d.digest:
            raise ValueError("Different data")
        n = len(prior["names"])
        state = {
            "format": 4,
            "names": prior["names"],
            "head": head,
            "prior": prior["prior"],
            "operating_points": prior["operating_points"],
            "events": prior["extension"]["names"][n:],
        }
        hashes[tag] = save_checkpoint(OUT / filename, state)
    write(OUT / "compact_hashes.json", hashes)


def verify(d, root, published, existing, variant="joint"):
    info = read((RESULTS if published else OUT) / "deep.json")
    model = (RESULTS if published else OUT) / f"{variant}_eval.pt"
    actual = read(RESULTS / f"{variant}.json") if published else None
    if actual:
        hashes = actual["models"]
    elif variant == "gate":
        hashes = read(OUT / "gate_study.json")["models"]
    elif variant == "future":
        hashes = {**read(OUT / "future_eval.json"), **read(OUT / "future_full.json")}
    else:
        hashes = read(OUT / "compact_hashes.json")
    full = (
        RESULTS.parent.parent / "checkpoints" if published else OUT
    ) / f"task3_{variant}.pt"
    if digest(model) != hashes["eval"] or digest(full) != hashes["full"]:
        raise ValueError("Modified checkpoint")
    ids = d.test
    y = d.y[ids]
    groups = d.groups[ids]
    low = d.x[ids, LEVEL] <= info["cutoff"]
    folder = OUT / variant
    with np.load(CACHE) as cache:
        identifiers = cache["ids"][ids].tolist()
    if not existing:
        predict_manifest(
            make_manifest(root, identifiers), root, folder, model=model, batch_size=32
        )
    p = probabilities(folder / "task3/classification.jsonl", identifiers)
    report = {
        "scope": "Exploratory direct single-window layer readout chosen after inspecting the individual expert holdout results.",
        "models": hashes,
        "n": info["n"],
        "operating_points": info["operating_points"],
        "cutoff": info["cutoff"],
        "holdout": {},
        "goals": info["goals"],
    }
    if variant == "future":
        report["scope"] = (
            "Exploratory single-window student selected on calibration after inspecting joint. Only training uses the later view as a teacher."
        )
    if variant == "gate":
        experiment = actual if actual else read(OUT / "gate_study.json")
        report.update(
            {key: experiment[key] for key in ("scope", "coefficients", "experts")}
        )
    baseline = np.load(UPGRADE / "public.npy")[ids]
    for name, m in (
        ("all", np.ones(len(ids), bool)),
        ("quiet", low),
        ("early", d.phase[ids] < 0),
        ("late", d.phase[ids] > 0),
    ):
        n = info["budgets"][name]["k"]
        values = metrics(y[m], p[m])
        values.update(
            ap=average_precision(y[m], p[m]),
            budget=n,
            hits=true_at_budget(y[m], p[m], n),
        )
        if variant == "joint":
            np.testing.assert_allclose(
                values["auroc"], info["holdout_single"]["joint"][name], atol=1e-6
            )
        if actual:
            exp = actual["holdout"][name]
            validate(y[m], p[m], exp)
            np.testing.assert_allclose(
                [values["ap"], values["hits"]], [exp["ap"], exp["hits"]], atol=1e-6
            )
        elif name in ("all", "quiet"):
            for tag, prev in (
                ("public", baseline),
                ("deep", np.load(OUT / "balanced.npy")),
            ):
                values["vs_" + tag] = compare(y[m], prev[m], p[m], groups[m])
        report["holdout"][name] = values
        print(name, values["auroc"], values["f1"], values["hits"], flush=True)
    if not published:
        if variant in ("gate", "future"):
            cached = np.load(OUT / f"{variant}.npy")
        else:
            with np.load(OUT / "test.npz") as src:
                np.testing.assert_array_equal(src["indices"], ids)
                cached = expit(src["joint"] + info["operating_points"]["balanced"])
        np.testing.assert_allclose(p, cached, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(p >= 0.5, cached >= 0.5)
        report["replay"] = {
            "windows": len(ids),
            "max_abs_error": float(abs(p - cached).max()),
            "class_disagreements": 0,
        }
        write(OUT / f"{variant}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--existing", action="store_true")
    parser.add_argument("--published", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--future", action="store_true")
    group.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = Data()
    if not args.published and not args.existing and not args.future and not args.gate:
        package(data)
    verify(
        data,
        args.input_root,
        args.published,
        args.existing,
        "gate" if args.gate else "future" if args.future else "joint",
    )
