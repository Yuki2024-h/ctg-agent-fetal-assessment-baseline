"""Analyze update times within each 4 Hz recording. Never infer from identifiers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.special import expit

from .data import N
from .evaluation import metrics, split
from .trees import fit_trees, predict_trees


def update_mask(x):
    """Detect repeated values on a five-update, eleven-sample acquisition grid."""
    change = x[:, 1:] != x[:, :-1]
    hist = np.stack([change[:, j::11].sum(1) for j in range(11)], axis=1)
    active = hist > 0
    stable = (active.sum(1) == 5) & active[:, 10] & (hist.sum(1) >= 100)
    # Fall back to all samples on other devices. This mask never changes
    # the 4 Hz input supplied to the U-Net or the original branches.
    valid = np.column_stack([np.ones(len(x), dtype=bool), active[:, np.arange(N - 1) % 11]])
    return valid | ~stable[:, None], stable


def phase(waves):
    """Return local sampling alignment. Fall back to a neutral code for other grids."""
    x = np.asarray(waves)
    mask, stable = update_mask(np.where((x >= 50) & (x <= 210), x, 0))

    # The two observed alignments differ in a single time step.
    def matches(offsets):
        return stable & np.all(mask[:, 1:12] == np.isin(np.arange(11), offsets), axis=1)

    early = matches([1, 3, 5, 7, 10])
    late = matches([1, 3, 5, 8, 10])
    return late.astype(np.float32) - early.astype(np.float32)


def descriptors(waves):
    x = np.asarray(waves, dtype=np.float32)
    good = np.isfinite(x) & (x >= 50) & (x <= 210)
    x = np.where(good, x, 0)
    mask, stable = update_mask(x)
    # The two observed grid phases both have five updates per eleven samples.
    sample = np.arange(N)
    time = np.broadcast_to(sample, (len(x), N))
    # For signals without the periodic hold, use a uniform grid of equal size.
    idx = np.broadcast_to(np.linspace(0, N - 1, 2180).round().astype(int), (len(x), 2180)).copy()
    if stable.any():
        idx[stable] = time[stable][mask[stable] & (time[stable] < 4796)].reshape(stable.sum(), 2180)
    raw = np.take_along_axis(x, idx, axis=1)
    ok = raw > 0
    # Spike suppression on true updates, not on artificially repeated frames.
    med = median_filter(raw, size=(1, 3), mode="nearest")
    clean = ok & (med > 0) & (abs(raw - med) < 9)
    rhythm = 60000 / np.where(clean, raw, 140)
    feats = {}

    def mean(v, m):
        return (v * m).sum(1) / m.sum(1).clip(1)

    def summarize(tag, v, m):
        avg = mean(v, m)
        feats[tag] = avg
        feats[tag + "_sd"] = np.sqrt(mean((v - avg[:, None]) ** 2, m))

    for region, use in [
        ("all", ok),
        ("early", ok & (idx < N // 2)),
        ("late", ok & (idx >= N // 2)),
    ]:
        v = use & clean
        count = v.sum(1).clip(1)
        feats[region + "_spike"] = ((~clean) & use).sum(1) / count
        feats[region + "_support"] = use.sum(1)
        summarize(region + "_level", raw, v)
        summarize(region + "_error", abs(raw - med), v)
        for lag in [1, 2, 4, 9, 27]:
            supported = v[:, lag:] & v[:, :-lag]
            d = rhythm[:, lag:] - rhythm[:, :-lag]
            summarize(region + f"_delta{lag}", abs(d), supported)
            feats[region + f"_flat{lag}"] = mean(d == 0, supported)
            feats[region + f"_tail{lag}"] = mean(abs(d) > 20, supported)
        a, b = np.diff(raw, axis=1)[:, :-1], np.diff(raw, axis=1)[:, 1:]
        use3 = v[:, :-2] & v[:, 1:-1] & v[:, 2:]
        feats[region + "_turn"] = mean(a * b < 0, use3)
        feats[region + "_stationary"] = mean((a == 0) & (b == 0), use3)
        feats[region + "_trend"] = mean(a * b > 0, use3)
        feats[region + "_steep"] = mean(np.maximum(abs(a), abs(b)) > 5, use3)
    for width in (27, 109, 327):

        def avg(a, size=width):
            return uniform_filter1d(a.astype(float), size, axis=1, mode="constant")

        support = avg(clean)
        smoothed = avg(clean * raw) / support.clip(0.01)
        std = np.sqrt((avg(clean * raw**2) / support.clip(0.01) - smoothed**2).clip(0))
        hi = support >= 0.85
        summarize(f"variability{width}", std, hi)
        feats[f"lull{width}"] = mean(std < 3, hi)
        feats[f"busy{width}"] = mean(std > 7, hi)
        for sign, name in ((1, "rise"), (-1, "fall")):
            z = (raw - smoothed) * sign
            for depth in (5, 10, 15):
                feats[f"{name}{width}_{depth}"] = mean((z - depth).clip(0), hi & clean)
    return np.column_stack(list(feats.values())).astype(np.float32), stable


def fit(folder, cache):
    z = np.load(cache)
    raw = np.load(cache.with_suffix(".waves.npy"), mmap_mode="r")
    blocks = []
    detected = 0
    for start in range(0, len(raw), 64):
        features, mask = descriptors(raw[start : start + 64])
        blocks.append(features)
        detected += int(mask.sum())
    new = np.vstack(blocks)
    print("update grid detected", detected, len(raw), new.shape, flush=True)
    y = z["y"]
    tr, ca, _ = split(z["groups"])
    x = np.column_stack([z["X"], np.load(folder / "events.npz")["X"], new])
    scores = []
    for seed in (52, 89):
        m = fit_trees(x[tr], y[tr], seed=seed, rounds=320)
        scores.append(predict_trees(m, x[ca]))
    report = {
        "grid_detected": detected,
        "n": len(raw),
        "additional_features": new.shape[1],
        "calibration_augmented_trees": metrics(y[ca], expit(np.mean(scores, axis=0))),
    }
    print(report)
    (folder / "cadence.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit(Path("runs/task3/upgrade"), Path("runs/task3/train.npz"))
