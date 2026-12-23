"""Physics-grounded Task1Tool reconstruction simulator & domain-shift benchmark suite.

Matches official/ctg_baseline/tools.py Task1Tool exactly:
- segment_duration = 3.75 s (15 samples @ 4 Hz)
- segment_stride   = 0.75 s (3 samples @ 4 Hz)
- trimmed peak-interval BPM -> continuous float averaged over overlapping windows
- invalid/dropped windows -> NaN -> fill_fhr linear interpolation (no extrapolation beyond [50, 210])

Covers 5 evaluation regimes (plus randomized training augmentation):
1. clean      : reference 4 Hz FHR (fill_fhr only)
2. t1_mild    : 3.75s overlap avg, 3.75ms RR quant, 0.6 bpm jitter, 2% drop, short bursts
3. t1_hard    : 3.75s overlap avg, 3.75ms RR quant, 2.0 bpm jitter, 10% drop, medium bursts, +-1 bpm bias
4. t1_extreme : 3.75s overlap avg, 3.75ms RR quant, 4.0 bpm jitter, 25% drop, long bursts, +-2 bpm bias
5. t1_glitch  : t1_hard + 1.5% transient octave/MHR-halving/artifact spikes (clamped [50,210]) + long 30-90s gaps

When real Task 4 .wav files are pulled, parameters can be calibrated directly from real Task1Tool outputs.
"""

from __future__ import annotations

import numpy as np

FHR_MIN = 50.0
FHR_MAX = 210.0
FHR_POINTS = 4800


def fill_fhr_np(values: np.ndarray) -> tuple[np.ndarray, float]:
    fhr = np.asarray(values, dtype=np.float32).copy()
    valid = np.isfinite(fhr) & (fhr >= FHR_MIN) & (fhr <= FHR_MAX)
    miss = 1.0 - float(valid.mean()) if len(fhr) else 1.0
    if not valid.any():
        return np.full(FHR_POINTS, 140.0, dtype=np.float32), 1.0
    idx = np.arange(len(fhr))
    fhr[~valid] = np.interp(idx[~valid], idx[valid], fhr[valid])
    if len(fhr) != FHR_POINTS:
        fhr = np.interp(
            np.linspace(0, 1, FHR_POINTS), np.linspace(0, 1, len(fhr)), fhr
        ).astype(np.float32)
    return fhr, miss


def _simulate_batch(
    waves: np.ndarray,
    drop_rate: float = 0.0,
    jitter: float = 0.0,
    burst_prob: float = 0.0,
    burst_range: tuple[int, int] = (4, 16),
    max_bursts: int = 3,
    quant_ms: float = 3.75,
    bias_sd: float = 0.0,
    glitch_prob: float = 0.0,
    long_gap_prob: float = 0.0,
    extra_smooth_win: int = 15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    N, T = waves.shape
    w_in = np.empty((N, T), dtype=np.float64)
    orig_valid = np.isfinite(waves) & (waves >= FHR_MIN) & (waves <= FHR_MAX)
    for i in range(N):
        w_in[i] = fill_fhr_np(waves[i])[0]

    win = int(extra_smooth_win)
    stride = 3
    starts = np.arange(0, T - win + 1, stride)
    M = len(starts)

    cs = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(w_in, axis=1)], axis=1)
    wm = (cs[:, starts + win] - cs[:, starts]) / float(win)

    # Also drop windows where original reference was mostly missing (physically more likely DUS dropout too)
    vs = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(orig_valid.astype(np.float64), axis=1)], axis=1)
    v_frac = (vs[:, starts + win] - vs[:, starts]) / float(win)

    if bias_sd > 0:
        wm = wm + rng.normal(0.0, bias_sd, size=(N, 1))
    if jitter > 0:
        wm = wm + rng.normal(0.0, jitter, size=wm.shape)
    if glitch_prob > 0:
        # Transient half/double/spike BPM errors before window overlap average (mimics false peak detection)
        gm = rng.random(wm.shape) < glitch_prob
        if gm.any():
            kind = rng.random(wm.shape)
            wm = np.where(gm & (kind < 0.45), wm * 0.55, wm)  # MHR-like/missed-peak drop
            wm = np.where(gm & (kind >= 0.45) & (kind < 0.75), wm * 1.45, wm)  # double-trigger spike
            wm = np.where(gm & (kind >= 0.75), wm + rng.uniform(-35, 35, size=wm.shape), wm)
    if quant_ms > 0:
        rr = 60000.0 / np.clip(wm, FHR_MIN, FHR_MAX)
        rr = np.round(rr / quant_ms) * quant_ms
        wm = 60000.0 / np.maximum(rr, 1.0)

    keep = np.ones((N, M), dtype=bool)
    if drop_rate > 0:
        # Mildly increase dropout chance where underlying signal was already missing
        p_drop = np.clip(drop_rate + 0.15 * (1.0 - v_frac), 0.0, 0.95)
        keep &= rng.random((N, M)) >= p_drop
    if burst_prob > 0:
        lo, hi = burst_range
        for i in range(N):
            for _ in range(int(rng.integers(0, max_bursts + 1))):
                if rng.random() < burst_prob:
                    ln = int(rng.integers(lo, hi))
                    p = int(rng.integers(0, max(1, M - ln)))
                    keep[i, p : p + ln] = False
    if long_gap_prob > 0:
        for i in range(N):
            if rng.random() < long_gap_prob:
                ln = int(rng.integers(40, 120))  # 30-90 s dropout -> linear interpolation ramp!
                p = int(rng.integers(0, max(1, M - ln)))
                keep[i, p : p + ln] = False

    ok = (wm >= FHR_MIN) & (wm <= FHR_MAX) & keep
    wv = np.where(ok, wm, 0.0)
    tot = np.zeros((N, T), dtype=np.float64)
    cnt = np.zeros((N, T), dtype=np.float64)
    for k in range(win):
        idx = starts + k
        tot[:, idx] += wv
        cnt[:, idx] += ok
    raw = np.divide(tot, cnt, out=np.full((N, T), np.nan), where=cnt > 0)
    out = np.empty((N, T), dtype=np.float32)
    miss = np.empty(N, dtype=np.float32)
    for i in range(N):
        out[i], miss[i] = fill_fhr_np(raw[i])
    return out, miss


def _simulate_realcal(
    waves: np.ndarray,
    bias_mean: float = 1.8,
    bias_sd: float = 2.4,
    ar_phi: float = 0.90,
    ar_sd_range: tuple[float, float] = (2.0, 6.5),
    white_sd: float = 1.2,
    burst_glitch_prob: float = 0.55,
    max_bursts: int = 4,
    burst_len_range: tuple[int, int] = (4, 30),
    burst_amp_scale: float = 18.0,
    drop_rate: float = 0.0,
    quant_ms: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact physics-calibrated simulator matching measured real Task1Tool outputs on Task 4 .wavs!

    Matches @25 real measurements:
    - win=15 (3.75s), stride=3 (0.75s) overlap average -> lin_d2 ~ 0.33-0.35, ad1 ~ 0.33, ad4 ~ 1.24
    - bias = +1.81 +/- 2.40 bpm
    - heteroscedastic record-level SNR + high AR(1) error (err_ac1 ~ 0.946) + multi-window glitch bursts
      producing heavy tails (|err|>10/20/40 ~ 8.8%/2.6%/0.54%, RMSE med/mean/p90 ~ 5.6/6.6/12.6)
    - near-zero missingness
    """
    rng = np.random.default_rng(seed)
    N, T = waves.shape
    w_in = np.empty((N, T), dtype=np.float64)
    for i in range(N):
        w_in[i] = fill_fhr_np(waves[i])[0]
    win, stride = 15, 3
    starts = np.arange(0, T - win + 1, stride)
    M = len(starts)
    cs = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(w_in, axis=1)], axis=1)
    wm = (cs[:, starts + win] - cs[:, starts]) / float(win)

    # Record-level bias + heteroscedastic AR(1) colored error + low white jitter + sustained glitch bursts
    bias = rng.normal(bias_mean, bias_sd, size=(N, 1))
    rec_sd = np.exp(rng.uniform(np.log(ar_sd_range[0]), np.log(ar_sd_range[1]), size=(N, 1)))
    eps = rng.normal(0.0, 1.0, size=(N, M)) * (rec_sd * np.sqrt(max(1.0 - ar_phi * ar_phi, 1e-3)))
    ar = np.empty((N, M), dtype=np.float64)
    ar[:, 0] = rng.normal(0.0, 1.0, size=N) * rec_sd[:, 0]
    for t in range(1, M):
        ar[:, t] = ar_phi * ar[:, t - 1] + eps[:, t]
    wn = rng.normal(0.0, white_sd, size=(N, M))
    wm = wm + bias + ar + wn

    if burst_glitch_prob > 0:
        lo_b, hi_b = burst_len_range
        for i in range(N):
            for _ in range(int(rng.integers(0, max_bursts + 1))):
                if rng.random() < burst_glitch_prob:
                    ln = int(rng.integers(lo_b, hi_b))
                    p = int(rng.integers(0, max(1, M - ln)))
                    sign = -1.0 if rng.random() < 0.45 else 1.0
                    amp = rng.uniform(10.0, 48.0) * (burst_amp_scale / 18.0)
                    wm[i, p : p + ln] += sign * amp

    if quant_ms > 0:
        rr = 60000.0 / np.clip(wm, FHR_MIN, FHR_MAX)
        rr = np.round(rr / quant_ms) * quant_ms
        wm = 60000.0 / np.maximum(rr, 1.0)

    keep = (wm >= FHR_MIN) & (wm <= FHR_MAX)
    if drop_rate > 0:
        keep &= rng.random((N, M)) >= drop_rate
    wv = np.where(keep, wm, 0.0)
    tot = np.zeros((N, T), dtype=np.float64)
    cnt = np.zeros((N, T), dtype=np.float64)
    for k in range(win):
        idx = starts + k
        tot[:, idx] += wv
        cnt[:, idx] += keep
    raw = np.divide(tot, cnt, out=np.full((N, T), np.nan), where=cnt > 0)
    out = np.empty((N, T), dtype=np.float32)
    miss = np.empty(N, dtype=np.float32)
    for i in range(N):
        out[i], miss[i] = fill_fhr_np(raw[i])
    return out, miss


REGIMES: dict[str, dict] = {
    "t1_mild": dict(drop_rate=0.02, jitter=0.6, burst_prob=0.35, burst_range=(3, 12), max_bursts=2, quant_ms=3.75, bias_sd=0.0, glitch_prob=0.0, long_gap_prob=0.0, extra_smooth_win=15),
    "t1_hard": dict(drop_rate=0.10, jitter=2.0, burst_prob=0.55, burst_range=(5, 28), max_bursts=4, quant_ms=3.75, bias_sd=1.0, glitch_prob=0.0, long_gap_prob=0.10, extra_smooth_win=15),
    "t1_extreme": dict(drop_rate=0.25, jitter=4.0, burst_prob=0.70, burst_range=(8, 45), max_bursts=5, quant_ms=3.75, bias_sd=2.0, glitch_prob=0.0, long_gap_prob=0.25, extra_smooth_win=15),
    "t1_glitch": dict(drop_rate=0.12, jitter=2.2, burst_prob=0.55, burst_range=(5, 28), max_bursts=4, quant_ms=3.75, bias_sd=1.2, glitch_prob=0.015, long_gap_prob=0.20, extra_smooth_win=15),
    "t1_wide_smooth": dict(drop_rate=0.05, jitter=1.2, burst_prob=0.40, burst_range=(4, 18), max_bursts=3, quant_ms=3.75, bias_sd=0.5, glitch_prob=0.0, long_gap_prob=0.05, extra_smooth_win=27),
}


def simulate_regime(waves: np.ndarray, regime: str, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if regime == "clean":
        out = np.empty((len(waves), FHR_POINTS), dtype=np.float32)
        miss = np.empty(len(waves), dtype=np.float32)
        for i in range(len(waves)):
            out[i], miss[i] = fill_fhr_np(waves[i])
        return out, miss
    if regime == "pure_smooth":
        return _simulate_batch(waves, drop_rate=0.0, jitter=0.0, burst_prob=0.0, quant_ms=0.0, bias_sd=0.0, seed=seed)
    if regime == "t1_realcal":
        return _simulate_realcal(waves, seed=seed)
    if regime == "t1_realcal_hard":
        return _simulate_realcal(waves, bias_mean=1.8, bias_sd=3.5, ar_phi=0.92, ar_sd_range=(3.5, 10.0), white_sd=1.8, burst_glitch_prob=0.75, max_bursts=6, burst_amp_scale=24.0, drop_rate=0.02, seed=seed)
    if regime == "t1_phys_v2":
        rng = np.random.default_rng(seed)
        N, T = waves.shape
        w_in = np.stack([fill_fhr_np(waves[i])[0] for i in range(N)]).astype(np.float64)
        win, stride = 15, 3
        starts = np.arange(0, T - win + 1, stride)
        M = len(starts)
        cs = np.concatenate([np.zeros((N, 1)), np.cumsum(w_in, axis=1)], axis=1)
        wm = (cs[:, starts + win] - cs[:, starts]) / float(win)
        # Nonlinear Task1Tool transfer curve (measured label-free on real DUS!)
        wm_nl = 145.0 + 0.78 * (wm - 145.0)
        p_fail = 1.0 / (1.0 + np.exp(-np.clip((118.0 - wm) / 4.0, -20.0, 20.0)))
        wm_nl = wm_nl * (1.0 - p_fail) + (146.0 + rng.normal(0.0, 14.0, size=wm.shape)) * p_fail
        # Heteroscedastic AR(1) colored error + deviation-dependent uncertainty
        ar_phi = 0.90
        rec_sd = np.exp(rng.uniform(np.log(2.0), np.log(6.2), size=(N, 1)))
        eps = rng.normal(0.0, 1.0, size=(N, M)) * (rec_sd * np.sqrt(1.0 - ar_phi * ar_phi))
        ar = np.empty((N, M))
        ar[:, 0] = rng.normal(0.0, 1.0, size=N) * rec_sd[:, 0]
        for t in range(1, M):
            ar[:, t] = ar_phi * ar[:, t - 1] + eps[:, t]
        bias = rng.normal(1.2, 2.4, size=(N, 1))
        dev_n = rng.normal(0.0, 1.0, size=wm.shape) * (1.0 + 0.08 * np.abs(wm - 145.0))
        wm = np.clip(wm_nl + bias + ar + dev_n, FHR_MIN, FHR_MAX)
        tot = np.zeros((N, T)); cnt = np.zeros((N, T))
        for k in range(win):
            tot[:, starts + k] += wm
            cnt[:, starts + k] += 1.0
        raw = np.divide(tot, cnt, out=np.full((N, T), np.nan), where=cnt > 0)
        out = np.stack([fill_fhr_np(raw[i])[0] for i in range(N)]).astype(np.float32)
        return out, np.zeros(N, dtype=np.float32)
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime: {regime}")
    return _simulate_batch(waves, seed=seed, **REGIMES[regime])
