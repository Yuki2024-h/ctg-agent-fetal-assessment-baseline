"""Multiscale, missingness-aware views of one 20-minute FHR. No cohort statistics."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .data import N


def run_lengths(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges[1::2] - edges[::2]


def _runs(out, key, mask, step):
    duration = run_lengths(mask) * step
    out[key + "_max"] = duration.max(initial=0)
    out[key + "_total"] = duration.sum()
    out[key + "_count15"] = (duration >= 15).sum()


def _curve(out, key, v):
    if not len(v):
        v = np.zeros(1)
    out[key + "_mean"] = v.mean()
    out[key + "_std"] = v.std()
    for p, q in zip((5, 50, 95), np.percentile(v, [5, 50, 95])):
        out[f"{key}_q{p}"] = q


def _burden(out, name, delta, usable):
    # Integrate excursions over several depth cutoffs instead of picking one
    # event definition. Test both brief deep and long shallow excursions.
    for sign, prefix in ((-1, "fall"), (1, "rise")):
        z = sign * delta
        for depth in (8, 15, 25):
            tag = f"{name}_{prefix}{depth}"
            _runs(out, tag, usable & (z >= depth), 1)
            out[tag + "_area"] = np.maximum(z - depth, 0)[usable].sum()
        for width in (15, 60, 180):
            support = uniform_filter1d(usable.astype(float), width, mode="constant")
            area = uniform_filter1d(np.maximum(z, 0) * usable, width, mode="constant")
            out[f"{name}_{prefix}_peak{width}"] = np.max(
                np.where(support >= 0.8, area / support.clip(0.1), 0)
            )


def _segments(out, probabilities, residual, valid):
    p = np.asarray(probabilities, dtype=float)
    if (
        p.shape != (3, N)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(0), 1, atol=2e-3)
    ):
        raise ValueError(
            "Expected Task 2 probabilities [baseline, acceleration, deceleration] x 4800"
        )
    out["seg_confidence"] = p.max(0).mean()
    for i, sign in ((1, 1), (2, -1)):
        weight = p[i] * valid
        out[f"seg_{i}_mass"] = weight.sum() / max(valid.sum(), 1)
        out[f"seg_{i}_area"] = np.dot(weight, np.maximum(sign * residual, 0)) / 4
        _runs(out, f"seg_{i}", weight >= 0.5, 0.25)


def extract(values, probabilities=None):
    """Return named descriptors and 240 time-ordered 5 s tokens for the neural branch."""
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (N,):
        raise ValueError("Expected 4800 FHR samples")
    valid = np.isfinite(x) & (x >= 50) & (x <= 210)
    raw = x[valid]
    idx = np.flatnonzero(valid)
    filled = np.interp(np.arange(N), idx, raw) if len(idx) else np.full(N, 140.0)
    out = {"coverage": valid.mean()}
    _runs(out, "gap", ~valid, 0.25)
    _curve(out, "level", raw)
    if not len(raw):
        raw = np.array([140.0])
    for p, val in zip((1, 10, 25, 75, 90, 99), np.percentile(raw, [1, 10, 25, 75, 90, 99])):
        out[f"level_q{p}"] = val
    out["skew_proxy"] = out["level_mean"] - out["level_q50"]
    for k in (100, 110, 120, 160, 170, 180):
        _runs(out, f"level_{k}", valid & ((x < k) if k < 140 else (x > k)), 0.25)

    sec = filled.reshape(-1, 4).mean(1)
    good = valid.reshape(-1, 4).mean(1) >= 0.75
    smooth = uniform_filter1d(sec, 5)
    blocks = sec.reshape(-1, 5)
    quality = valid.reshape(-1, 20).mean(1)
    local = blocks.mean(1)
    # Compute robust local reference trajectories at two different time scales.
    references = {}
    for width in (19, 61):
        trend = median_filter(local, size=width, mode="nearest")
        baseline = np.interp(np.arange(len(sec)), np.arange(len(local)) * 5 + 2, trend)
        _curve(out, f"trend{width}", trend[quality >= 0.75])
        _burden(out, f"ref{width}", smooth - baseline, good)
        references[width] = baseline
    fast, baseline = references[19], references[61]
    delta = sec - baseline
    residual = filled - np.repeat(baseline, 4)
    if probabilities is not None:
        _segments(out, probabilities, residual, valid)

    # Scale-wise asymmetry and phase-aligned changes around rising/falling anchors.
    for lag in (1, 4, 16, 60, 240):
        use = valid[lag:] & valid[:-lag]
        d = (filled[lag:] - filled[:-lag])[use]
        if not len(d):
            d = np.zeros(1)
        out[f"diff{lag}_mad"] = np.abs(d).mean()
        out[f"diff{lag}_rms"] = np.sqrt(np.square(d).mean())
        out[f"diff{lag}_flat"] = (d == 0).mean()
        out[f"diff{lag}_asym"] = (d * abs(d)).mean()
        out[f"diff{lag}_jump"] = (abs(d) > 10).mean()
    rr = 60000.0 / filled
    for w in (4, 15, 60):
        r = rr.reshape(-1, w).mean(1)
        ok = valid.reshape(-1, w).mean(1) >= 0.8
        d = np.diff(r)
        anchors = ok[:-1] & ok[1:]
        _curve(out, f"ibi{w}", abs(d[anchors]))
        inner = anchors[1:-1] & anchors[2:] & anchors[:-2]
        swing = (r[3:] + r[2:-1] - r[1:-2] - r[:-3]) * 0.25
        for sign in (-1, 1):
            chosen = inner & (sign * d[1:-1] > 0)
            out[f"anchor{w}_{sign}"] = swing[chosen].mean() if chosen.any() else 0.0

    # Energy and periodicity. The detrended view suppresses the FHR level.
    spectrum = np.abs(np.fft.rfft(delta * good * np.hanning(len(delta)))) ** 2
    freq = np.fft.rfftfreq(len(delta))
    for lo, hi in ((0.003, 0.03), (0.03, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.5)):
        band = spectrum[(freq >= lo) & (freq < hi)]
        out[f"band{lo}"] = np.log1p(band.sum())
        out[f"peak{lo}"] = band.max() / (1 + band.sum())
    for w in (30, 60, 240):
        windows = sec.reshape(-1, w)
        keep = good.reshape(-1, w).mean(1) >= 0.8
        _curve(out, f"window{w}_std", windows.std(1)[keep])
        _curve(out, f"window{w}_range", np.ptp(windows, axis=1)[keep])
        _curve(out, f"window{w}_mean", windows.mean(1)[keep])
    # A low-variability period after a drop may differ from the same drop
    # followed by a prompt recovery. Exclude incomplete contexts.
    for w in (15, 45):
        center = np.arange(w, len(sec) - w)
        u = uniform_filter1d(delta, w)
        ok = uniform_filter1d(good.astype(float), 2 * w + 1)[center] > 0.9
        for sign in (-1, 1):
            z = sign * (smooth - baseline)
            take = center[ok & (z[center] > 10)]
            change = sign * (u[take + w // 2] - u[take - w // 2])
            out[f"recovery{w}_{sign}"] = change.mean() if len(change) else 0.0
            out[f"residual{w}_{sign}"] = sign * u[take + w].mean() if len(take) else 0.0

    shape = (-1, 20)
    increments = np.diff(filled.reshape(shape), axis=1)
    token = np.stack(
        [
            (local - 140) / 20,
            (local - np.median(local)) / 15,
            (local - fast.reshape(-1, 5).mean(1)) / 10,
            delta.reshape(-1, 5).mean(1) / 12,
            blocks.std(1) / 4,
            np.ptp(blocks, axis=1) / 10,
            np.abs(increments).mean(1) / 2,
            (increments == 0).mean(1),
            (blocks[:, -1] - blocks[:, 0]) / 6,
            np.diff(local, prepend=local[0]) / 8,
            quality,
        ]
    )
    return out, np.clip(token, -6, 6).astype(np.float32)
