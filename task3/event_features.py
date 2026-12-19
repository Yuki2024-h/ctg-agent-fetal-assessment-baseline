"""Single-window descriptors from frozen Task 2 posteriors and observed FHR."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from .data import N


def _mean(x):
    return x.mean() if x.size else 0.0


def _sum_over(x, start, stop):
    prefix = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    return prefix[stop] - prefix[start]


def _episodes(out, key, prob, depth, usable, movement, opposite):
    # Use one-second probabilities so a noisy 4 Hz boundary does not count as
    # several events. Never bridge a gap with a high posterior alone.
    for threshold in (0.25, 0.5, 0.8):
        active = usable & (prob >= threshold)
        edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
        left, right = edges[::2], edges[1::2]
        duration = right - left
        label = key + str(int(threshold * 100))
        out[label + "_count15"] = (duration >= 15).sum()
        out[label + "_max"] = duration.max(initial=0)
        out[label + "_seconds"] = duration.sum()
        if threshold != 0.5:
            continue
        # Preserve short but deep events as well as longer excursions.
        keep = duration >= 5
        start, stop = left[keep], right[keep]
        length = stop - start
        area = _sum_over(depth.clip(0), start, stop)
        out[key + "_area_max"] = area.max(initial=0)
        out[key + "_area_mean"] = _mean(area)
        out[key + "_depth_mean"] = _mean(area / length)
        out[key + "_count60"] = (length >= 60).sum()
        out[key + "_recurrences"] = (start[1:] - stop[:-1] < 120).sum()

        # Compare event shoulders with at least 80% observed coverage on both
        # sides. Measure other-class rebound separately from baseline return.
        interior = (start >= 30) & (stop + 30 <= len(prob))
        a, b = start[interior], stop[interior]
        before = _sum_over(usable, a - 30, a)
        after = _sum_over(usable, b, b + 30)
        good = (before >= 24) & (after >= 24)
        a, b = a[good], b[good]
        pre = _sum_over(depth, a - 30, a) / before[good]
        post = _sum_over(depth, b, b + 30) / after[good]
        out[key + "_residual"] = _mean(post)
        out[key + "_drift"] = _mean(post - pre)
        out[key + "_rebound"] = _mean(_sum_over(opposite, b, b + 30) / after[good])
        out[key + "_activity_change"] = _mean(
            _sum_over(movement, b, b + 30) / after[good]
            - _sum_over(movement, a - 30, a) / before[good]
        )


def describe_events(wave, probabilities):
    """Return finite, ordered features for [baseline, acceleration, deceleration]."""
    x = np.asarray(wave, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if x.shape != (N,) or p.shape != (3, N):
        raise ValueError("Expected FHR [4800] and probabilities [3, 4800]")
    if (
        not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or np.max(np.abs(p.sum(0) - 1)) > 0.002
    ):
        raise ValueError("Invalid Task 2 posterior")
    valid = np.isfinite(x) & (x >= 50) & (x <= 210)
    count = valid.reshape(-1, 4).sum(1)
    usable = count >= 3
    observed = np.where(valid, x, 0.0)
    sec = observed.reshape(-1, 4).sum(1) / count.clip(1)
    weights = (p * valid).reshape(3, -1, 4).sum(2) / count.clip(1) * usable
    base, rise, fall = weights
    delta = np.abs(np.diff(observed, prepend=0))
    adjacent = valid & np.r_[False, valid[:-1]]
    movement = (delta * adjacent).reshape(-1, 4).sum(1)
    movement = movement / adjacent.reshape(-1, 4).sum(1).clip(1) * usable

    # Build a soft non-event reference. A long event with no local support
    # falls back to the recording's own background rather than a fitted prior.
    observed_mean = _mean(sec[usable])
    background = (base @ sec + observed_mean) / (base.sum() + 1)
    support = uniform_filter1d(base, 241, mode="constant")
    trend = (uniform_filter1d(base * sec, 241, mode="constant") + 0.02 * background) / (
        support + 0.02
    )
    residual = (sec - trend) * usable
    out = {
        "ev_background": background,
        "ev_trend_sd": trend[usable].std() if usable.any() else 0,
        "ev_base_mad": base @ np.abs(residual) / max(base.sum(), 1),
        "ev_base_activity": base @ movement / max(base.sum(), 1),
        "ev_uncertainty": (usable - (weights**2).sum(0)).sum() / max(usable.sum(), 1),
        "ev_balance": (fall.sum() - rise.sum()) / (rise.sum() + fall.sum() + 15),
    }
    # Variation in the background only, without excursions inflating the range.
    w = base.reshape(-1, 60)
    v = residual.reshape(-1, 60)
    mass = w.sum(1)
    center = (v * w).sum(1) / mass.clip(1)
    spread = np.sqrt(((v - center[:, None]) ** 2 * w).sum(1) / mass.clip(1))[mass >= 30]
    out["ev_base_quiet_minutes"] = (spread < 2).sum()
    out["ev_base_busy_minutes"] = (spread > 6).sum()
    out["ev_base_sd_mean"] = _mean(spread)
    out["ev_base_sd_min"] = spread.min() if spread.size else 0
    for key, prob, depth, other in (
        ("ev_rise", rise, residual, fall),
        ("ev_fall", fall, -residual, rise),
    ):
        mass = max(prob.sum(), 1)
        burden = prob * depth.clip(0)
        out[key + "_mass"] = prob.sum()
        out[key + "_confidence"] = prob @ prob / mass
        out[key + "_activity"] = prob @ movement / mass
        out[key + "_area"] = burden.sum()
        out[key + "_depth"] = burden.sum() / mass
        out[key + "_mismatch"] = prob @ (-depth).clip(0) / mass
        out[key + "_deep"] = prob @ (depth > 20)
        out[key + "_late_fraction"] = burden[600:].sum() / (burden.sum() + 15)
        for width in (15, 60, 180):
            out[f"{key}_peak{width}"] = uniform_filter1d(burden, width, mode="constant").max()
        _episodes(out, key, prob, depth, usable, movement, other)
    return {name: float(value) for name, value in out.items()}
