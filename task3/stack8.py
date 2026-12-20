"""Screen single-record and research-only two-record candidates on grouped folds."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .context8 import OUT, auc
from .deep_maps import cache
from .deep_oof import folds
from .deep_readout import Predictor
from .deep_scores import get
from .quiet_data import LEVEL, cutoff
from .rank_policy import columns
from .refine import RESULTS, read, weights, write
from .research import Data

EXTRA = (
    "joint",
    "future",
    "teacher",
    "visible",
    "native",
    "flow",
    "decoder",
    "contrast",
)


def extras(full):
    path = (
        RESULTS.parent.parent / "checkpoints/task3_future.pt"
        if full
        else RESULTS / "future_eval.pt"
    )
    source = weights(RESULTS / "deep_study.pt")["full" if full else "dev"]
    heads = {k: source[k] for k in EXTRA if k in source}
    heads["future"] = weights(path)["head"]
    prefix = "full" if full else "dev"
    for k in ("teacher", "visible"):
        params = weights(OUT / f"{prefix}_bridge_{k}.pt")
        if params["digest"] != heads["joint"]["digest"]:
            raise ValueError("Changed data")
        heads[k] = {**params, "kind": "joint", "encoders": heads["joint"]["encoders"]}
    return {k: heads[k] for k in EXTRA}


def level1(d, part, maps):
    ix = d.ca if part == "cal" else d.test
    recipe = read(RESULTS / "deep.json")["recipe"]
    s = get(d, part)
    heads = extras(False)
    for k in ("future", "teacher", "visible"):
        net = Predictor(heads[k])
        s[k] = np.concatenate(
            [net.logits(maps[j], d.x[j], d.phase[j]) for j in np.array_split(ix, 64)]
        )
    return np.column_stack([columns(s, recipe), *[s[k] for k in EXTRA]])


def encode(x, phase, level, scale, nonlinear):
    base = np.column_stack([x, np.ones(len(x))])
    parts = [base, scale * base * phase[:, None]]
    if nonlinear:
        # Allow individual heads to saturate at different levels of evidence.
        risk = np.tanh(x.mean(1) * 0.5)
        parts.extend(
            [
                0.45 * np.tanh(x),
                0.18 * base * level[:, None],
                0.12 * base * risk[:, None],
            ]
        )
    return np.column_stack(parts)


def optimize(x, y, penalty):
    y = y.astype(float)
    # Group-level class balance is kept intact. Resample pairs deterministically.
    rng = np.random.default_rng(1923)
    pos, neg = [rng.choice(np.flatnonzero(y == label), 24576) for label in (1, 0)]

    def loss(b):
        z = x @ b
        delta = z[neg] - z[pos]
        risk = np.mean(np.logaddexp(0, z) - y * z)
        value = 0.55 * risk + 0.45 * np.logaddexp(0, delta).mean()
        g = 0.55 * (expit(z) - y) / len(y)
        diff = 0.45 * expit(delta) / len(neg)
        g += np.bincount(neg, diff, minlength=len(y)) - np.bincount(
            pos, diff, minlength=len(y)
        )
        return value + penalty * (b @ b), x.T @ g + 2 * penalty * b

    r = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def cv(x, y, g):
    for p in (0.003, 0.015, 0.07):
        z = np.empty(len(x))
        for tr, va in folds(g):
            z[va] = x[va] @ optimize(x[tr], y[tr], p)
        yield p, z


def screen(d):
    ix = d.ca
    x = level1(d, "cal", cache(d))
    np.savez(OUT / "single_cal.npz", x=x, indices=ix, digest=d.digest)
    g = d.groups[ix]
    y = d.y[ix]
    a = d.phase[ix]
    v = np.log((1 + d.x[ix, LEVEL]) / (1 + cutoff(d)))
    masks = {
        "all": np.ones(len(ix), bool),
        "quiet": v <= 0,
        "early": a < 0,
        "late": a > 0,
    }
    scores = {}
    candidates = {}
    # Keep matched controls separate so the gain from transferring context is visible.
    for name, ind in (
        ("prior", list(range(25))),
        ("no_teacher", [i for i in range(x.shape[1]) if i not in (27, 28)]),
        ("new", list(range(x.shape[1]))),
        ("compact", list(range(21, x.shape[1]))),
    ):
        for phase in (0.20, 0.55, 1.0):
            for nonlinear in (False, True):
                h = encode(x[:, ind], a, v, phase, nonlinear)
                for p, z in cv(h, y, g):
                    key = f"{name}_{phase}_{int(nonlinear)}_{p}"
                    scores[key] = {k: auc(y[m], z[m]) for k, m in masks.items()}
                    candidates[key] = {
                        "ind": ind,
                        "phase": phase,
                        "nonlinear": nonlinear,
                        "penalty": p,
                    }
        k = max(
            (k for k in scores if k.startswith(name + "_")),
            key=lambda k: scores[k]["all"],
        )
        print(k, scores[k], flush=True)
    choice = max(
        (k for k in candidates if k.startswith(("new_", "compact_"))),
        key=lambda k: scores[k]["all"],
    )
    c = candidates[choice]
    h = encode(x[:, c["ind"]], a, v, c["phase"], c["nonlinear"])
    write(
        OUT / "single_frozen.json",
        {
            "cv": scores,
            "choice": choice,
            "recipe": {
                **c,
                "beta": optimize(h, y, c["penalty"]).tolist(),
                "cutoff": cutoff(d),
            },
        },
    )


def aligned(idx, p):
    if (
        p.shape != (len(idx) // 2, 2)
        or len(np.unique(idx)) != len(idx)
        or not np.array_equal(np.sort(p.ravel()), np.sort(idx))
    ):
        raise ValueError("Missing or duplicate observations")
    loc = np.argsort(idx)
    return loc[np.searchsorted(idx[loc], p)]


if __name__ == "__main__":
    screen(Data())
