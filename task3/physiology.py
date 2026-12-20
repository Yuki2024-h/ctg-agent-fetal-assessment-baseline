"""Scale-specific rate changes, entropy and phase-rectified recovery at the update grid."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.special import expit

from .evaluation import metrics
from .hard import OUT, global_design, global_fit
from .native_rate import grid
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .research import Data
from .trajectory import trends


def profiles(raw):
    """Do not bridge invalid intervals or compare excursions with the other half."""
    ok = np.isfinite(raw) & (raw >= 50) & (raw <= 210)
    x = np.where(ok, raw, 140.0)
    rr = 60000 / x
    parts = []

    def avg(v, w):
        return (v * w).sum(-1) / w.sum(-1).clip(1)

    def moments(v, w):
        m = avg(v, w)
        parts.extend([m, np.sqrt(avg((v - m[:, None]) ** 2, w))])

    adj = ok[:, 1:] & ok[:, :-1]
    delta = np.diff(x, axis=1)
    # Shannon entropy and concentration of short runs, not a patient identity feature.
    for lag in (1, 4, 16):
        v = x[:, lag:] - x[:, :-lag]
        good = ok[:, lag:] & ok[:, :-lag]
        counts = np.stack(
            [avg(np.abs(v) == i, good) for i in range(6)] + [avg(np.abs(v) > 5, good)],
            1,
        )
        parts.extend(
            [
                -(counts * np.log(counts.clip(1e-8))).sum(1),
                (counts**2).sum(1),
                *counts.T,
            ]
        )
        u, v = delta[:, lag:], delta[:, :-lag]
        valid = adj[:, lag:] & adj[:, :-lag]
        for s in (-1, 1):
            weight = valid & (s * v > 0)
            moments(u * s, weight)
            parts.extend([avg(s * u < 0, weight), avg(v * u, weight)])
    for lag in (1, 4, 12, 40):
        a, b = rr[:, lag:], rr[:, :-lag]
        good = ok[:, lag:] & ok[:, :-lag]
        jump = a - b
        moments(abs(jump), good)
        # Rectify anchors by the sign of the adjacent average change.
        pad = lag * 2
        mass = uniform_filter1d(ok.astype(np.float32), lag, axis=1, mode="constant")
        smoothed = uniform_filter1d(rr, lag, axis=1, mode="constant")
        span = np.arange(pad, rr.shape[1] - pad)
        before, after = smoothed[:, span - lag], smoothed[:, span]
        valid = (mass[:, span - lag] > 0.99) & (mass[:, span] > 0.99)
        for sign in (-1, 1):
            anchors = valid & ((after - before) * sign > 0)
            moments((after - before) * sign, anchors)
            for offset in (-2, 1, 2):
                k = span + offset * lag
                use = anchors & (mass[:, k] > 0.99)
                response = (smoothed[:, k] - 0.5 * (before + after)) * sign
                moments(response, use)
    # Modulation strength and asymmetry of short-term variability at longer scales.
    for w in (11, 55, 219):

        def mean(v, width=w):
            return uniform_filter1d(v.astype(np.float32), width, axis=1, mode="nearest")

        weight = mean(ok)
        reliable = (weight > 0.85) & ok
        trend = mean(rr * ok) / weight.clip(0.1)
        fast = rr - trend
        activity = mean(abs(fast) * ok) / weight.clip(0.1)
        moments(activity, reliable)
        for sign in (-1, 1):
            region = reliable & (fast * sign > 0)
            moments(abs(fast), region)
            parts.extend(
                [
                    avg(fast * sign > 25, region),
                    avg(fast * sign > 50, region),
                    avg(abs(fast) / (1 + activity), region),
                ]
            )
        for lag in (1, 5, 20):
            good = reliable[:, lag:] & reliable[:, :-lag]
            products = fast[:, lag:] * fast[:, :-lag]
            parts.extend([avg(products, good), avg(products < 0, good)])
    return np.column_stack(parts).astype(np.float32)


def physiology(waves, alignment):
    x = np.asarray(waves, dtype=np.float32)
    a = np.asarray(alignment)
    readings = np.empty((len(x), 2182), np.float32)
    for code in np.unique(a):
        ids = np.flatnonzero(a == code)
        indices = grid(code) if code else np.linspace(0, 4799, 2182).round().astype(int)
        readings[ids] = x[np.ix_(ids, indices)]
    return profiles(readings.reshape(-1, 1091)).reshape(len(x), -1)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.mid, self.scale, self.beta = (
            state[k].numpy() for k in ("center", "scale", "beta")
        )

    def logits(self, waves, features, tokens, alignment):
        raw = np.column_stack([features, trends(tokens), physiology(waves, alignment)])
        return (
            global_design(transform(raw, self.mid, self.scale), np.asarray(alignment))
            @ self.beta
        )


def fit(full):
    d = Data()
    ix = np.arange(len(d.y)) if full else d.tr

    def build(i):
        return np.column_stack(
            [d.x[i], trends(d.tokens[i]), physiology(d.waves[i], d.phase[i])]
        )

    raw = np.vstack([build(i) for i in np.array_split(ix, 1 + len(ix) // 96)])
    print(raw.shape, flush=True)
    lo, mid, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, (hi - lo) * 0.5, 1.0)
    x = transform(raw, mid, scale)
    low = d.x[:, LEVEL] <= cutoff(d)
    beta = global_fit(x, d.y[ix], d.phase[ix], low[ix])
    state = {
        "digest": d.digest,
        "center": torch.from_numpy(mid),
        "scale": torch.from_numpy(scale),
        "beta": torch.from_numpy(beta),
    }
    prefix = "full" if full else "dev"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / f"{prefix}_physiology.pt")
    if not full:
        model = Predictor(state)
        p = expit(
            np.concatenate(
                [
                    model.logits(d.waves[i], d.x[i], d.tokens[i], d.phase[i])
                    for i in np.array_split(d.ca, 36)
                ]
            )
        )
        truth = d.y[d.ca]
        mask = low[d.ca]
        print(metrics(truth, p), metrics(truth[mask], p[mask]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    torch.set_num_threads(2)
    fit(parser.parse_args().full)
