"""Evaluate per-window expert weights as a separate alternative to a fixed blend."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .chase_policy import fit
from .deep_maps import OUT, cache
from .deep_oof import folds
from .deep_readout import Predictor
from .deep_scores import get
from .evaluation import metrics
from .quiet_data import LEVEL, cutoff
from .rank_experiment import digest
from .rank_policy import columns, predict
from .refine import RESULTS, read, weights, write
from .research import Data
from .train import save_checkpoint


def level_one(d, part, maps):
    idx = d.ca if part == "cal" else d.test
    s = get(d, part)
    phase = d.phase[idx]
    student = Predictor(weights(RESULTS / "future_eval.pt")["head"])
    distill = np.concatenate(
        [student.logits(maps[i], d.x[i], d.phase[i]) for i in np.array_split(idx, 60)]
    )
    logits = [s["joint"], distill]
    for name in ("deep", "chase", "pool"):
        recipe = read(RESULTS / f"{name}.json")["recipe"]
        x = columns(s, recipe)
        if part == "cal":
            z = np.empty(len(x))
            for tr, va in folds(d.groups[idx]):
                r = fit(
                    x[tr],
                    d.y[idx[tr]],
                    phase[tr],
                    d.x[idx[tr], LEVEL] <= cutoff(d),
                    recipe,
                    {},
                )
                z[va] = predict(x[va], phase[va], r)
        else:
            z = predict(x, phase, recipe)
        logits.append(z)
    logits.append(s["public_native"])
    x = np.column_stack(logits)
    return x, features_for(x, phase, d.x[idx, LEVEL], cutoff(d))


def features_for(x, phase, variability, threshold):
    level = np.log((1 + variability) / (1 + threshold))
    spread = x.std(1).clip(max=2.0)
    risk = np.tanh(x.mean(1) * 0.6)
    features = np.column_stack(
        [
            np.ones(len(x)),
            phase,
            level,
            level * phase,
            risk,
            abs(risk),
            spread,
            phase * spread,
        ]
    )
    return features


def objective(b, x, f, y):
    beta = b.reshape(f.shape[1], x.shape[1])
    w = softmax(f @ beta, axis=1)
    z = np.sum(w * x, axis=1)
    grad = (expit(z) - y)[:, None] * w * (x - z[:, None])
    loss = np.mean(np.logaddexp(0, z) - y * z)
    return loss + 0.0005 * (b @ b), (f.T @ grad).ravel() / len(y) + 0.001 * b


class Gate:
    def __init__(self, state):
        self.beta = np.asarray(state["coefficients"])
        self.recipes = state["recipes"]
        self.cutoff = state["cutoff"]
        self.full = state["full"]
        self.sources = state["sources"]
        self.native = self.recipes[0]["names"].index("public_native")
        if self.beta.shape != (8, 6) or not np.isfinite(self.beta).all():
            raise ValueError("Invalid gate coefficients")

    def restore(self, folder):
        def load(name):
            path = folder / (f"task3_{name}.pt" if self.full else f"{name}_eval.pt")
            if digest(path) != self.sources[name]:
                raise ValueError("Gate checkpoint dependency mismatch")
            return weights(path)

        base = load("deep")
        for r in self.recipes:
            if r["names"] != base["branches"][: len(r["names"])] or not r["average"]:
                raise ValueError("Unexpected score order")
        for name in ("joint", "future"):
            head = load(name)
            if head["names"] + head["events"] != base["extension"]["names"]:
                raise ValueError("Gate feature mismatch")
            base["extension"]["deep"][name] = head["head"]
            base["branches"].append(name)
        # Gate.logits supplies its own original, unpadded stack coefficients.
        base["phase_blend"] = None
        return base

    def logits(self, values, a, variability):
        heads = [values[:, -2], values[:, -1]]
        heads.extend(predict(values[:, : len(r["names"])], a, r) for r in self.recipes)
        x = np.column_stack([*heads, values[:, self.native]])
        context = features_for(x, a, variability, self.cutoff)
        return (softmax(context @ self.beta, axis=1) * x).sum(1)


def package(beta, d):
    recipes = [
        read(RESULTS / f"{name}.json")["recipe"] for name in ("deep", "chase", "pool")
    ]
    result = {}
    for stage, filename in (("eval", "gate_eval.pt"), ("full", "task3_gate.pt")):
        sources = {
            key: read(RESULTS / f"{key}.json")["models"][stage]
            for key in ("deep", "joint", "future")
        }
        state = {
            "format": 5,
            "full": stage == "full",
            "coefficients": beta.tolist(),
            "recipes": recipes,
            "cutoff": cutoff(d),
            "sources": sources,
        }
        result[stage] = save_checkpoint(OUT / filename, state)
    return result


def run(d):
    maps = cache(d)
    x, f = level_one(d, "cal", maps)
    result = minimize(
        objective,
        np.zeros(x.shape[1] * f.shape[1]),
        args=(x, f, d.y[d.ca]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11},
    )
    if not result.success:
        raise RuntimeError(result.message)
    beta = result.x.reshape(f.shape[1], x.shape[1])
    hashes = package(beta, d)
    v, u = level_one(d, "test", maps)
    score = (softmax(u @ beta, axis=1) * v).sum(1)
    q = d.x[d.test, LEVEL] <= cutoff(d)
    a = d.phase[d.test]
    report = {
        "scope": "Retrospective nonlinear calibration study. Gate trained on grouped out-of-fold logits of three stacks and fixed predictions from the other heads. Reused evaluation split.",
        "models": hashes,
        "experts": ["joint", "future", "deep", "chase", "pooled", "public"],
        "coefficients": beta.tolist(),
        "holdout": {},
    }
    for name, m in (
        ("all", np.ones(len(q), bool)),
        ("quiet", q),
        ("early", a < 0),
        ("late", a > 0),
    ):
        report["holdout"][name] = metrics(d.y[d.test][m], expit(score[m] + 0.2))
        print(name, report["holdout"][name]["auroc"], flush=True)
    np.save(OUT / "gate.npy", expit(score + 0.2))
    write(OUT / "gate_study.json", report)


if __name__ == "__main__":
    run(Data())
