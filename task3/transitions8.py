"""Within-window lagged covariance and directed transitions of frozen activations."""

from __future__ import annotations

import numpy as np

from .context8 import OUT, auc, fit
from .deep_maps import CUTS, cache
from .deep_readout import describe
from .domain7 import center
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import write
from .research import Data

LAYERS = (3, 9, 11, 12, 18)


def blocks(maps):
    return np.concatenate(
        [maps[:, CUTS[k] : CUTS[k + 1]] for k in LAYERS], axis=1
    ).astype(np.float32)


def projection(maps, idx):
    # Equal sampling over fit windows. No sampling from calibration or assessment.
    rng = np.random.default_rng(2193)
    x = blocks(maps[rng.choice(idx, min(len(idx), 1100), replace=False)])
    h = x.transpose(0, 2, 1).reshape(-1, x.shape[1])
    mean = h.mean(0)
    sd = h.std(0).clip(0.01)
    h = (h - mean) / sd
    e, v = np.linalg.eigh(h.T @ h / len(h))
    return mean, sd, v[:, -16:] / np.sqrt(e[-16:].clip(0.01))


def moments(maps, params):
    mu, sd, b = params
    x = blocks(maps).transpose(0, 2, 1)
    x = (((x - mu) / sd).clip(-8, 8) @ b).clip(-5, 5)
    x = x.reshape(len(x), 2, 30, -1)
    center = x.mean(2, keepdims=True)
    h = x - center
    a = np.swapaxes(h, -2, -1)
    cov = a @ h / 30
    diag = np.triu_indices(h.shape[-1])
    out = [cov[:, :, diag[0], diag[1]]]
    for lag in (1, 5):
        gram = a[:, :, :, :-lag] @ h[:, :, lag:] / (30 - lag)
        # Antisymmetric components are sensitive to temporal reversal.
        rev = np.swapaxes(gram, -2, -1)
        out.extend(
            [(gram + rev)[:, :, diag[0], diag[1]], (gram - rev)[:, :, diag[0], diag[1]]]
        )
    # Cross-half displacement of the dominant activation subspace.
    delta = center[:, 1, 0] - center[:, 0, 0]
    out.append(delta[:, :, None] * delta[:, None, :])
    return [
        np.concatenate([k.reshape(len(k), -1) for k in subset], axis=1)
        for subset in ([out[0], out[-1]], [out[1], out[3]], [out[2], out[4]])
    ]


def design(x, a):
    return np.column_stack([x, 0.32 * x * a[:, None], a]).astype(np.float32)


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    maps = cache(d)
    proj = projection(maps, d.tr)
    seq = np.r_[d.tr, d.ca, d.test]
    rows = []
    for chunk in np.array_split(seq, 260):
        m = maps[chunk]
        rows.append([describe(m, d.x[chunk], "joint"), *moments(m, proj)])
    data = []
    for parts in zip(*rows, strict=True):
        h = np.vstack(parts)
        data.append(transform(h, *center(h[: len(d.tr)])))
    del rows
    n, c = len(d.tr), len(d.ca)
    recipes = {
        "joint": [1, 0, 0, 0],
        "state": [1, 0.4, 0, 0],
        "transition": [1, 0.28, 0.28, 0.28],
        "direction": [1, 0, 0, 0.4],
        "dynamic_only": [0, 1, 1, 1],
        "transition_light": [1, 0.17, 0.17, 0.17],
    }
    results = {}
    values = {}
    for name, scale in recipes.items():
        h = design(
            np.column_stack([k * w for k, w in zip(data, scale, strict=True) if w]),
            d.phase[seq],
        )
        for l2 in (0.025, 0.10):
            b = fit(h[:n], d.y[d.tr], l2)
            z = h[n:] @ b[:-1] + b[-1]
            key = f"{name}_{l2}"
            results[key] = auc(d.y[d.ca], z[:c])
            print(key, results[key], flush=True)
            values[key] = z
        del h
    choice = max(
        (k for k in results if not k.startswith("joint")), key=lambda k: results[k]
    )
    base = values["joint_0.025"][c:]
    candidate = values[choice][c:]
    q = d.x[d.test, LEVEL] <= cutoff(d)
    report = {"cv_calibration": results, "choice": choice, "holdout": {}}
    for name, z in (
        ("joint", base),
        ("transition_choice", candidate),
        ("residual", candidate - base),
    ):
        if name == "residual":
            from scipy.special import logit

            from .deep_maps import OUT as previous

            z = logit(np.load(previous / "gate.npy")) - 0.2 + 0.5 * z
        report["holdout"][name] = {
            k: auc(d.y[d.test][m], z[m])
            for k, m in (
                ("all", np.ones(len(q), bool)),
                ("quiet", q),
                ("early", d.phase[d.test] < 0),
                ("late", d.phase[d.test] > 0),
            )
        }
    print(report["holdout"], flush=True)
    write(OUT / "transition.json", report)


if __name__ == "__main__":
    run(Data())
