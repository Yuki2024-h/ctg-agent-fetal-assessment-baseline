"""Separate background dynamics, consistent events and short acquisition artifacts."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .event_features import describe_events
from .features import run_lengths


def _summary(out, name, values):
    v = values if values.size else np.zeros(1)
    out[name + "_mean"] = v.mean()
    out[name + "_sd"] = v.std()
    out[name + "_low"], out[name + "_high"] = np.percentile(v, [10, 90])


def select_signal(wave, probabilities):
    """Keep a noise channel rather than silently discarding difficult intervals."""
    original = np.asarray(wave, dtype=np.float64)
    valid = np.isfinite(original) & (original >= 50) & (original <= 210)
    x = np.where(valid, original, 0)
    out = describe_events(wave, probabilities)
    # An isolated spike can have the same amplitude as a sustained excursion.
    # Use a 2.25 s median reference only for the selective view.
    m = median_filter(x, 9, mode="nearest")
    reliable = valid & (np.abs(x - m) <= 9)
    artifact = valid & ~reliable
    raw_diff = np.diff(x, prepend=x[0])
    ok = reliable & np.r_[False, reliable[:-1]]
    dx = np.where(ok, raw_diff, 0)
    out["artifact_count"] = artifact.sum()
    out["artifact_max"] = run_lengths(artifact).max(initial=0)
    out["artifact_drop"] = np.maximum(m - x, 0)[artifact].sum()
    out["artifact_rise"] = np.maximum(x - m, 0)[artifact].sum()
    # The expected reference uses the baseline posterior only. Long gaps
    # contribute no evidence. The same fallback is used at both endpoints.
    b, a, d = np.asarray(probabilities, dtype=np.float64) * reliable
    background = (b @ x + 140) / (1 + b.sum())
    trend = (uniform_filter1d(x * b, 721) + 0.01 * background) / (uniform_filter1d(b, 721) + 0.01)
    z = (x - trend) * reliable
    quiet = (b > 0.85) & ok
    for label, mask in (("bg", quiet), ("clean", ok)):
        q = np.abs(dx[mask])
        q = q if q.size else np.zeros(1)
        out[label + "_flat"] = (q == 0).mean()
        out[label + "_rough"] = (q > 3).mean()
        out[label + "_mad"] = q.mean()
        out[label + "_drift"] = dx[mask].sum() / max(mask.sum(), 1)
        out[label + "_max_flat"] = run_lengths(mask & (dx == 0)).max(initial=0)
        # 30 s tiles, at least 15 s of local support.
        support = mask.reshape(-1, 120).sum(1)
        for name, field in (("energy", np.abs(dx)), ("deviation", np.abs(z))):
            level = (field * mask).reshape(-1, 120).sum(1) / support.clip(1)
            _summary(out, label + "_" + name, level[support >= 60])
        for lag in (1, 4, 16):
            use = mask[lag:] & mask[:-lag]
            u, v = dx[lag:][use], dx[:-lag][use]
            out[f"{label}_reversal{lag}"] = (u * v < 0).sum() / max(1, use.sum())
            out[f"{label}_cov{lag}"] = np.sum(u * v) / max(1, use.sum())

    # Compare local change at 1.25 s with the change at 1 minute, limited
    # to the parts judged to be baseline. Never join across missing readings.
    rr = 60000 / np.where(reliable, x, 140)
    support = b.reshape(-1, 5).sum(1)
    rr5 = (rr * b).reshape(-1, 5).sum(1) / support.clip(0.01)
    usable = support > 3.5
    for lag in (1, 4, 12, 48):
        mask = usable[lag:] & usable[:-lag]
        diff = (rr5[lag:] - rr5[:-lag])[mask]
        _summary(out, f"rr_clean{lag}", abs(diff))

    # Neural branch consumes 240 ordered patches. Keep original coverage
    # and activity across rejected samples as separate channels.
    def total(v):
        return v.reshape(-1, 20).sum(1)

    def mean(v, w):
        return total(v * w) / total(w).clip(0.01)

    coverage = total(reliable) / 20
    peak = np.max(np.abs(dx).reshape(-1, 20), axis=1)
    bg = mean(x, b)
    tokens = np.stack(
        [
            (trend.reshape(-1, 20).mean(1) - 140) / 20,
            mean(z, reliable) / 10,
            mean(np.abs(z), reliable) / 8,
            mean(np.abs(dx), ok) / 2,
            peak / 8,
            mean(dx == 0, ok),
            mean(np.abs(dx) > 3, ok),
            total(artifact) / 20,
            total(valid) / 20,
            total(a) / 20,
            total(d) / 20,
            mean(np.maximum(z, 0), a) / 15,
            mean(np.maximum(-z, 0), d) / 15,
            mean(abs(dx), b * ok) / 2,
            (bg - background) / 15 * (total(b) > 8),
            (total(b * (1 - b)) + total(a * (1 - a)) + total(d * (1 - d))) / 20,
            coverage,
        ]
    )
    return out, np.clip(tokens, -6, 6).astype(np.float32)
