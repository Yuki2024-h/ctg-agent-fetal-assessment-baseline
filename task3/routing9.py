"""Nonlinear and phase-conditional fusion of the frozen single-record candidates."""

from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .deep_oof import folds
from .limit9 import collect
from .quiet_data import LEVEL, cutoff
from .refine import read, write
from .research import Data
from .stage9 import OUT, ledger


def context(x, a, level, mode):
    m = x.mean(1)
    u = np.tanh(m * 0.65)
    spread = x.std(1)
    pieces = [a, np.ones(len(x)), u, abs(u), spread, a * spread, level, a * level]
    if mode == "full":
        pieces.extend(
            [
                u * a,
                u * spread,
                np.tanh(x - m[:, None]),
                a[:, None] * np.tanh(x - m[:, None]),
            ]
        )
    return np.column_stack(pieces)


def objective(b, f, x, p, y, reg, use_pairs):
    w = softmax(f @ b.reshape(f.shape[1], x.shape[1]) + p, axis=1)
    z = (w * x).sum(1)
    grad = (expit(z) - y) / len(y)
    loss = np.mean(np.logaddexp(0, z) - z * y)
    if use_pairs:
        from .chase_policy import smooth_auc

        v, g = smooth_auc(z, y, 0.65)
        loss = 0.5 * (v + loss)
        grad = 0.5 * (g + grad)
    return loss + reg * (b @ b), (
        f.T @ (grad[:, None] * w * (x - z[:, None]))
    ).ravel() + 2 * reg * b


def fit(x, f, y, settings):
    prior, reg, pair = settings
    p = np.zeros(x.shape[1])
    p[:2] = prior
    r = minimize(
        objective,
        np.zeros(f.shape[1] * len(p)),
        args=(f, x, p, y, reg, pair),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 180, "ftol": 1e-10, "maxls": 40},
    )
    if not r.success:
        raise RuntimeError(r.message)
    return r.x.reshape(f.shape[1], -1), p


def infer(x, f, params):
    w, p = params
    return (x * softmax(f @ w + p, axis=1)).sum(1)


def run(d, temporal=False):
    report_path = OUT / ("temporal_routing.json" if temporal else "routing.json")

    def inputs(part):
        s = collect(d, part)
        s["cubature"] = np.load(OUT / "cubature.npz")["all_" + part]
        if temporal:
            idx = d.ca if part == "cal" else d.test
            for key, field in (
                ("minute", ""),
                ("innovation", read(OUT / "innovation.json")["choice"] + "_"),
                ("latent", "0.0_"),
            ):
                with np.load(OUT / f"{key}.npz") as src:
                    if str(src["digest"]) != d.digest or not np.array_equal(
                        idx, src[part + "_indices"]
                    ):
                        raise ValueError("Changed temporal scores")
                    s[key] = src[field + part]
            return np.column_stack(
                [
                    s[k]
                    for k in (
                        "minute",
                        "prior",
                        "conditional_normal_student",
                        "innovation",
                        "latent",
                        "impulse_all",
                        "cubature",
                        "dynamics_weight",
                    )
                ]
            )
        return np.column_stack(
            [
                s[k]
                for k in (
                    "prior",
                    "conditional_normal_student",
                    "impulse_all",
                    "dynamics_residual",
                    "copula_early",
                    "influence",
                    "adapt",
                    "forest_all",
                    "cubature",
                    "slack_all",
                )
            ]
        )

    x = inputs("cal")
    i = d.ca
    a = d.phase[i]
    v = np.log((1 + d.x[i, LEVEL]) / (1 + cutoff(d)))
    scores = {}
    params = {}
    for name in ("basic", "full"):
        h = context(x, a, v, name)
        for prior in (0.0, 2.5):
            for reg in (0.00012, 0.001):
                for pair in (False,) if temporal else (False, True):
                    settings = (prior, reg, pair)
                    z = np.empty(len(i))
                    for tr, va in folds(d.groups[i]):
                        model = fit(x[tr], h[tr], d.y[i][tr], settings)
                        z[va] = infer(x[va], h[va], model)
                    key = f"{name}_{prior}_{reg}_{int(pair)}"
                    scores[key] = ledger(d, i, z)
                    params[key] = (name, fit(x, h, d.y[i], settings))
                    print(key, scores[key]["all"], scores[key]["early"], flush=True)
    choices = {k: max(scores, key=lambda j: scores[j][k]) for k in ("all", "early")}
    result = {"calibration_meta_cv": scores, "choice": choices, "holdout": {}}
    write(report_path, result)
    x = inputs("test")
    i = d.test
    a = d.phase[i]
    v = np.log((1 + d.x[i, LEVEL]) / (1 + cutoff(d)))
    for label, key in choices.items():
        name, weights = params[key]
        z = infer(x, context(x, a, v, name), weights)
        result["holdout"][label] = ledger(d, i, z)
    print(result["holdout"], flush=True)
    write(report_path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal", action="store_true")
    run(Data(), parser.parse_args().temporal)
