"""Single-record sliced distribution features guided by fit-only cross-window covariance."""

from __future__ import annotations

import numpy as np

from .conditional9 import basis, design
from .context8 import fit
from .fusion import risk_logit
from .impulse9 import standardized
from .label_process import ordered_pairs
from .latent9 import prepare
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger


def axes(x, pairs, privileged):
    # Whiten with a regularized within-minute covariance. Fit groups only.
    left, right = pairs.T
    sample = x[left].reshape(-1, x.shape[-1])
    other = x[right].reshape(sample.shape)
    cov = (sample.T @ sample + other.T @ other) / (2 * len(sample))
    e, v = np.linalg.eigh(cov)
    if not privileged:
        return v[:, -48:] / np.sqrt(e[-48:].clip(0.1))
    whiten = (v / np.sqrt(e.clip(0) + 0.2)) @ v.T
    # Only disjoint ten-minute endpoints train the shared directions.
    u = x[left, :10].mean(1) @ whiten
    z = x[right, 10:].mean(1) @ whiten
    cross = (u.T @ z) / len(pairs)
    _, shared = np.linalg.eigh((cross + cross.T) / 2.0)
    return whiten @ shared[:, -48:]


def slices(x, proj):
    h = (x @ proj).reshape(len(x), 2, 10, -1)
    s = np.sort(h, axis=2)
    # L2 distance between the ten order statistics is proportional to W2.
    gap = s[:, 1] - s[:, 0]
    return np.concatenate(
        [
            s.reshape(len(x), -1),
            np.sqrt((gap**2).mean(1)),
            gap.mean(1),
            (h[:, 1, -3:].mean(1) - h[:, 0, :3].mean(1)),
        ],
        axis=1,
    )


def run(d):
    pairs = ordered_pairs(d, d.tr)
    x = prepare(d)
    sample = x[d.tr].reshape(-1, x.shape[-1])
    mu, sd = sample.mean(0), sample.std(0).clip(0.05)
    del sample
    x -= mu
    x /= sd
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    k = basis(d)
    idx = np.r_[d.ca, d.test]
    values = {}
    metrics = {}
    for privileged in (False, True):
        proj = axes(x, pairs, privileged)
        h = np.vstack([slices(t, proj) for t in np.array_split(x, 80)])
        h = standardized(h, d.tr) / np.sqrt(h.shape[1]).astype(np.float32)
        for strength in (0.05, 0.18, 0.5):
            z = design(np.column_stack([k, strength * h]), d.phase, public, 0.35)
            b = fit(z[d.tr], d.y[d.tr], 0.000015)
            tag = f"{'transfer' if privileged else 'local'}_{strength}"
            values[tag] = z[idx] @ b[:-1] + b[-1]
            metrics[tag] = ledger(d, d.ca, values[tag][: len(d.ca)])
            print(tag, metrics[tag], flush=True)
    choice = {
        kind: max(
            (k for k in metrics if k.startswith(kind)),
            key=lambda k: metrics[k]["all"] + metrics[k]["early"],
        )
        for kind in ("local", "transfer")
    }
    report = {"choice": choice, "calibration": metrics, "holdout": {}}
    write(OUT / "transport.json", report)
    for kind, key in choice.items():
        report["holdout"][kind] = ledger(d, d.test, values[key][len(d.ca) :])
    write(OUT / "transport.json", report)
    print(report["holdout"], flush=True)


if __name__ == "__main__":
    run(Data())
