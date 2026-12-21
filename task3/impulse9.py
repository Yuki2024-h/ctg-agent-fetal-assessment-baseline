"""Fused-head occlusion and joint-view canonical transfer."""

from __future__ import annotations

import numpy as np

from .context8 import fit
from .domain7 import center
from .fusion import risk_logit
from .kernel8 import kernel
from .label_process import ordered_pairs
from .outside import transform
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features
from .tangent8 import landmarks


def standardized(x, idx):
    return transform(x, *center(x[idx]))


def factors(x, idx, n=128):
    h = x[idx]
    vals, axes = np.linalg.eigh(h.T @ h / len(idx))
    z = x @ axes[:, -n:]
    return z / np.sqrt(vals[-n:].clip(0.12))


def canonical(z, tr):
    """Fit the dynamics on the fit pairs only. Transform each row by its own phase."""
    u, v = z[tr[:, 0]], z[tr[:, 1]]
    mu, mv = u.mean(0), v.mean(0)
    u = u - mu
    v = v - mv

    def whiten(x):
        eig, vec = np.linalg.eigh(x.T @ x / len(x))
        return (vec / np.sqrt(eig.clip(0) + 0.25)) @ vec.T

    a, b = whiten(u), whiten(v)
    left, s, right = np.linalg.svd((a @ (u.T @ v) @ b) / len(u), full_matrices=False)
    return (z - mu) @ (a @ left), (z - mv) @ (b @ right.T), s


def kernel_features(x, idx, size):
    v = landmarks(x[idx], size)
    e, b = np.linalg.eigh(kernel(v, v, "ntk").astype(float))
    w = (b / np.sqrt(e.clip(0.003))).astype(np.float32)
    return np.vstack([kernel(z, v, "ntk") @ w for z in np.array_split(x, 35)])


def run(d):
    joint, local = load_features(d)
    tr = ordered_pairs(d, d.tr)
    native = risk_logit(np.load(UPGRADE / "public.npy"))
    h = standardized(joint, d.tr)
    p = standardized(local, d.tr)
    v = np.column_stack([native, local[:, local.shape[1] // 2]])
    a = d.phase
    candidates = {}
    scores = {}
    idx = np.r_[d.ca, d.test]

    def screen(name, z, scales=(0.18, 0.55), reg=(0.01, 0.05), factor=1.0):
        for scale in scales:
            x = np.column_stack(
                [
                    z,
                    scale * a[:, None] * z,
                    0.23 * factor * v,
                    0.23 * factor * v * a[:, None],
                    0.18 * factor * a,
                ]
            ).astype(np.float32)
            for l2 in reg:
                b = fit(x[d.tr], d.y[d.tr], l2)
                key = f"{name}_{scale}_{l2}"
                candidates[key] = x[idx] @ b[:-1] + b[-1]
                scores[key] = ledger(d, d.ca, candidates[key][: len(d.ca)])
                print(key, scores[key]["all"], scores[key]["early"], flush=True)
            del x

    screen("probes", p, (0.32,), (0.004, 0.02), 12.0)
    screen("union", np.column_stack([h, 0.42 * p]), (0.32,), (0.025, 0.1), 30.0)
    z = np.column_stack([factors(h, d.tr, 192), factors(p, d.tr, 64)])
    u, w, s = canonical(z, tr)
    aligned = np.where(a[:, None] < 0, u, w)
    joint_state = np.column_stack([z, 1.2 * aligned * s, aligned[:, :48] ** 2])
    screen("cca", joint_state, reg=(0.006, 0.024), factor=12.0)
    k = kernel_features(np.column_stack([h, 0.9 * p]), d.tr, 1280)
    screen("localNTK", k, scales=(0.25, 0.5), reg=(0.000007, 0.000025))
    screen(
        "ccaNTK",
        np.column_stack([k, 0.013 * joint_state]),
        scales=(0.25, 0.5),
        reg=(0.000007, 0.000025),
    )
    choice = {
        name: max(scores, key=lambda key: scores[key][name])
        for name in ("all", "early")
    }
    result = {"calibration": scores, "choice": choice, "holdout": {}}
    write(OUT / "impulse.json", result)
    values = {}
    for target, key in choice.items():
        pred = candidates[key]
        values[target + "_cal"] = pred[: len(d.ca)]
        values[target + "_test"] = pred[len(d.ca) :]
        result["holdout"][target] = ledger(d, d.test, values[target + "_test"])
    print(result["holdout"], flush=True)
    np.savez(
        OUT / "impulse.npz",
        **values,
        cal_indices=d.ca,
        test_indices=d.test,
        digest=d.digest,
    )
    write(OUT / "impulse.json", result)


if __name__ == "__main__":
    run(Data())
