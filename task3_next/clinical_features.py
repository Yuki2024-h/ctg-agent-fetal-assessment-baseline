"""Comprehensive single-window obstetric CTG & HRV feature extractor.

Strictly single-window: takes one (4800,) 4 Hz FHR waveform and optional (3, 4800)
Task 2 segmentation probability array. Zero cross-record info, zero IDs, zero UC.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

N = 4800


def _safe_stats(arr: np.ndarray, prefix: str, out: dict[str, float], quantiles=(5, 25, 50, 75, 95)) -> None:
    if arr.size == 0:
        out[f"{prefix}_mean"] = 0.0
        out[f"{prefix}_std"] = 0.0
        out[f"{prefix}_max"] = 0.0
        for q in quantiles:
            out[f"{prefix}_q{q}"] = 0.0
        return
    out[f"{prefix}_mean"] = float(arr.mean())
    out[f"{prefix}_std"] = float(arr.std())
    out[f"{prefix}_max"] = float(arr.max())
    qs = np.percentile(arr, quantiles)
    for q, val in zip(quantiles, qs):
        out[f"{prefix}_q{q}"] = float(val)


def _run_stats(mask: np.ndarray, step: float = 0.25) -> tuple[float, float, float, float]:
    if not mask.any():
        return 0.0, 0.0, 0.0, 0.0
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    durs = (edges[1::2] - edges[::2]) * step
    return float(durs.sum()), float(durs.max()), float((durs >= 15.0).sum()), float(durs.mean())


def _native_updates(x: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Deduplicate the 5-per-11 sample-hold grid if present; else return uniform 2180 grid."""
    change = x[1:] != x[:-1]
    hist = np.array([change[j::11].sum() for j in range(11)], dtype=np.int32)
    active = hist > 0
    stable = bool((active.sum() == 5) and active[10] and (hist.sum() >= 100))
    if stable:
        mask = np.r_[True, active[np.arange(N - 1) % 11]]
        idx = np.flatnonzero(mask & (np.arange(N) < 4796))
        if idx.size == 2180:
            return x[idx], valid[idx], 1.0
    idx = np.linspace(0, N - 1, 2180).round().astype(np.int32)
    return x[idx], valid[idx], 0.0


def _segment_features(x: np.ndarray, raw_valid: np.ndarray, filled: np.ndarray,
                      baseline: np.ndarray, probs: np.ndarray | None, prefix: str, out: dict[str, float]) -> None:
    """Extract rich physiological features on a single slice (whole or sub-window)."""
    m = x.size
    v_vals = x[raw_valid]
    cov = float(raw_valid.mean())
    out[f"{prefix}_cov"] = cov
    out[f"{prefix}_zero_frac"] = float((x == 0).mean())
    out[f"{prefix}_low_bad"] = float(((x > 0) & (x < 50)).mean())
    out[f"{prefix}_high_bad"] = float((x > 210).mean())
    if v_vals.size < 20:
        v_vals = np.array([140.0], dtype=np.float64)
    mu = float(v_vals.mean())
    sd = float(v_vals.std())
    out[f"{prefix}_mean"] = mu
    out[f"{prefix}_std"] = sd
    qs = np.percentile(v_vals, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    for q, val in zip((1, 5, 10, 25, 50, 75, 90, 95, 99), qs):
        out[f"{prefix}_q{q}"] = float(val)
    iqr = float(qs[5] - qs[3])
    out[f"{prefix}_iqr"] = iqr
    out[f"{prefix}_p95_p05"] = float(qs[7] - qs[1])
    out[f"{prefix}_tail_asym"] = float((qs[7] - qs[4]) - (qs[4] - qs[1]))
    out[f"{prefix}_tail_ratio"] = float((qs[7] - qs[4]) / (qs[4] - qs[1] + 1.0))
    centered = v_vals - mu
    s_safe = max(sd, 0.5)
    out[f"{prefix}_skew"] = float(np.mean((centered / s_safe) ** 3))
    out[f"{prefix}_kurt"] = float(np.mean((centered / s_safe) ** 4))
    out[f"{prefix}_mad"] = float(np.median(np.abs(v_vals - qs[4])))
    out[f"{prefix}_tachy155"] = float((raw_valid & (x > 155)).mean())
    out[f"{prefix}_tachy160"] = float((raw_valid & (x > 160)).mean())
    out[f"{prefix}_tachy170"] = float((raw_valid & (x > 170)).mean())
    out[f"{prefix}_brady115"] = float((raw_valid & (x < 115)).mean())
    out[f"{prefix}_brady110"] = float((raw_valid & (x < 110)).mean())
    out[f"{prefix}_brady100"] = float((raw_valid & (x < 100)).mean())

    # Residual from local baseline
    res = filled - baseline
    r_v = res[raw_valid]
    if r_v.size < 10:
        r_v = np.zeros(1)
    r_sd = max(float(r_v.std()), 0.5)
    out[f"{prefix}_res_std"] = float(r_v.std())
    out[f"{prefix}_res_skew"] = float(np.mean(((r_v - r_v.mean()) / r_sd) ** 3))
    out[f"{prefix}_res_kurt"] = float(np.mean(((r_v - r_v.mean()) / r_sd) ** 4))
    for d in (5, 8, 12, 15, 20, 25):
        out[f"{prefix}_fall{d}_area"] = float(np.maximum(-res - d, 0.0)[raw_valid].mean())
        out[f"{prefix}_rise{d}_area"] = float(np.maximum(res - d, 0.0)[raw_valid].mean())
        out[f"{prefix}_fall{d}_frac"] = float((raw_valid & (res <= -d)).mean())
        out[f"{prefix}_rise{d}_frac"] = float((raw_valid & (res >= d)).mean())

    # Dawes-Redman STV (3.75 s = 15 samples)
    rr = 60000.0 / np.clip(filled, 50.0, 210.0)
    n_ep = m // 15
    if n_ep >= 4:
        ep_rr = rr[: n_ep * 15].reshape(n_ep, 15).mean(1)
        ep_ok = raw_valid[: n_ep * 15].reshape(n_ep, 15).mean(1) >= 0.6
        d_ep = np.abs(np.diff(ep_rr))
        ok_ep = ep_ok[:-1] & ep_ok[1:] & (d_ep < 100.0)
        out[f"{prefix}_stv_ms"] = float(d_ep[ok_ep].mean()) if ok_ep.any() else 0.0
        out[f"{prefix}_stv_p90"] = float(np.percentile(d_ep[ok_ep], 90)) if ok_ep.any() else 0.0
        out[f"{prefix}_stv_std"] = float(d_ep[ok_ep].std()) if ok_ep.any() else 0.0
        d_ep_raw = np.abs(np.diff(ep_rr))[ep_ok[:-1] & ep_ok[1:]]
        out[f"{prefix}_stv_raw_ms"] = float(d_ep_raw.mean()) if d_ep_raw.size else 0.0
    else:
        for k in ("stv_ms", "stv_p90", "stv_std", "stv_raw_ms"):
            out[f"{prefix}_{k}"] = 0.0

    # Short/medium/long-lag differences & PRSA
    for lag in (1, 4, 8, 16, 40, 120):
        if m > lag + 1:
            ok_l = raw_valid[lag:] & raw_valid[:-lag]
            dl = filled[lag:] - filled[:-lag]
            dv = dl[ok_l] if ok_l.any() else np.zeros(1)
            out[f"{prefix}_d{lag}_rms"] = float(np.sqrt(np.mean(dv * dv)))
            out[f"{prefix}_d{lag}_abs"] = float(np.mean(np.abs(dv)))
            out[f"{prefix}_d{lag}_p95"] = float(np.percentile(np.abs(dv), 95))
            # PRSA AC / DC on HR
            s_cur = filled[lag:]
            dc_m = ok_l & (dl < 0) & (-dl < 0.08 * s_cur)
            ac_m = ok_l & (dl > 0) & (dl < 0.08 * s_cur)
            out[f"{prefix}_dc{lag}"] = float(-dl[dc_m].mean()) if dc_m.any() else 0.0
            out[f"{prefix}_ac{lag}"] = float(dl[ac_m].mean()) if ac_m.any() else 0.0
        else:
            for k in (f"d{lag}_rms", f"d{lag}_abs", f"d{lag}_p95", f"dc{lag}", f"ac{lag}"):
                out[f"{prefix}_{k}"] = 0.0

    # Dropout-adjacent drop
    bad = ~raw_valid
    if bad.any() and raw_valid.any():
        adj = (np.convolve(bad.astype(np.int32), np.ones(41, np.int32), mode="same") > 0) & raw_valid
        out[f"{prefix}_gap_drop"] = float((qs[4] - x[adj]).mean()) if adj.any() else 0.0
        out[f"{prefix}_gap_sd"] = float(x[adj].std()) if adj.any() else 0.0
    else:
        out[f"{prefix}_gap_drop"] = 0.0
        out[f"{prefix}_gap_sd"] = 0.0

    # Task 2 probability summaries
    if probs is not None:
        pb, pa, pd = probs[0], probs[1], probs[2]
        out[f"{prefix}_t2_acc_mean"] = float(pa.mean())
        out[f"{prefix}_t2_dec_mean"] = float(pd.mean())
        out[f"{prefix}_t2_base_mean"] = float(pb.mean())
        out[f"{prefix}_t2_acc_p95"] = float(np.percentile(pa, 95))
        out[f"{prefix}_t2_dec_p95"] = float(np.percentile(pd, 95))
        out[f"{prefix}_t2_dec_max"] = float(pd.max())
        out[f"{prefix}_t2_acc_max"] = float(pa.max())
        out[f"{prefix}_t2_dec_gt3"] = float((pd >= 0.3).mean())
        out[f"{prefix}_t2_dec_gt5"] = float((pd >= 0.5).mean())
        out[f"{prefix}_t2_dec_gt7"] = float((pd >= 0.7).mean())
        out[f"{prefix}_t2_acc_gt5"] = float((pa >= 0.5).mean())
        out[f"{prefix}_t2_ent"] = float(-np.sum(np.clip(probs, 1e-6, 1.0) * np.log(np.clip(probs, 1e-6, 1.0)), axis=0).mean())
        # Joint decel probability × residual depth
        dw = pd * raw_valid
        out[f"{prefix}_t2_dec_depth"] = float(np.dot(dw, np.maximum(-res, 0.0)) / max(raw_valid.sum(), 1))
        out[f"{prefix}_t2_dec_sqdepth"] = float(np.dot(dw, np.maximum(-res, 0.0) ** 2) / max(raw_valid.sum(), 1))
        out[f"{prefix}_t2_dec_quiet"] = float(np.dot(dw, np.maximum(6.0 - np.abs(res), 0.0)) / max(raw_valid.sum(), 1))
        out[f"{prefix}_t2_acc_height"] = float(np.dot(pa * raw_valid, np.maximum(res, 0.0)) / max(raw_valid.sum(), 1))
        tot, mx, cnt15, mn_d = _run_stats(pd >= 0.5, 0.25)
        out[f"{prefix}_t2_dec_run_max"] = mx
        out[f"{prefix}_t2_dec_run_cnt15"] = cnt15
        out[f"{prefix}_t2_dec_run_mean"] = mn_d
        _, amx, acnt15, _ = _run_stats(pa >= 0.5, 0.25)
        out[f"{prefix}_t2_acc_run_max"] = amx
        out[f"{prefix}_t2_acc_run_cnt15"] = acnt15


def _event_morphology(res: np.ndarray, valid: np.ndarray, mask: np.ndarray, prefix: str, out: dict[str, float]) -> None:
    """Detailed event morphology (count, duration, nadir/peak, area, slope asymmetry, IEI)."""
    m = mask & valid
    if not m.any():
        for k in ("cnt", "dur_sum", "dur_max", "dur_mean", "dur_cnt15", "dur_cnt60",
                  "amp_max", "amp_mean", "amp_sum", "area_sum", "area_max",
                  "asym_mean", "iei_mean", "iei_min", "iei_std", "last_pos", "time_w_amp"):
            out[f"{prefix}_{k}"] = 0.0
        return
    edges = np.flatnonzero(np.diff(np.r_[False, m, False]))
    starts, ends = edges[::2], edges[1::2]
    durs = (ends - starts) * 0.25
    keep = durs >= 5.0
    if not keep.any():
        keep = np.ones_like(durs, dtype=bool)
    starts, ends, durs = starts[keep], ends[keep], durs[keep]
    amps, areas, asyms, centers = [], [], [], []
    for s, e in zip(starts, ends):
        seg = np.abs(res[s:e])
        pk_i = int(np.argmax(seg))
        amps.append(float(seg[pk_i]))
        areas.append(float(seg.sum() * 0.25))
        down = max(pk_i, 1)
        up = max((e - s) - pk_i, 1)
        # >0 means slow recovery (longer recovery than fall = concerning!)
        asyms.append(float((up - down) / (up + down)))
        centers.append(float(0.5 * (s + e) / N))
    amps = np.asarray(amps)
    areas = np.asarray(areas)
    asyms = np.asarray(asyms)
    centers = np.asarray(centers)
    out[f"{prefix}_cnt"] = float(len(durs))
    out[f"{prefix}_dur_sum"] = float(durs.sum())
    out[f"{prefix}_dur_max"] = float(durs.max())
    out[f"{prefix}_dur_mean"] = float(durs.mean())
    out[f"{prefix}_dur_cnt15"] = float((durs >= 15.0).sum())
    out[f"{prefix}_dur_cnt60"] = float((durs >= 60.0).sum())
    out[f"{prefix}_amp_max"] = float(amps.max())
    out[f"{prefix}_amp_mean"] = float(amps.mean())
    out[f"{prefix}_amp_sum"] = float(amps.sum())
    out[f"{prefix}_area_sum"] = float(areas.sum())
    out[f"{prefix}_area_max"] = float(areas.max())
    out[f"{prefix}_asym_mean"] = float(asyms.mean())
    if len(starts) >= 2:
        iei = (starts[1:] - ends[:-1]) * 0.25
        out[f"{prefix}_iei_mean"] = float(iei.mean())
        out[f"{prefix}_iei_min"] = float(iei.min())
        out[f"{prefix}_iei_std"] = float(iei.std())
    else:
        out[f"{prefix}_iei_mean"] = 1200.0
        out[f"{prefix}_iei_min"] = 1200.0
        out[f"{prefix}_iei_std"] = 0.0
    out[f"{prefix}_last_pos"] = float(centers[-1])
    out[f"{prefix}_time_w_amp"] = float(np.dot(centers, areas) / (areas.sum() + 1e-6))


def _perm_entropy(x: np.ndarray, order: int, delay: int) -> float:
    n = x.size - (order - 1) * delay
    if n < 20:
        return 0.0
    if order == 3:
        a0 = x[:n]
        a1 = x[delay : delay + n]
        a2 = x[2 * delay : 2 * delay + n]
        code = (a0 > a1).astype(np.int32) * 4 + (a1 > a2).astype(np.int32) * 2 + (a0 > a2).astype(np.int32)
        cnt = np.bincount(code, minlength=8).astype(np.float64)
    else:
        a0 = x[:n]
        a1 = x[delay : delay + n]
        a2 = x[2 * delay : 2 * delay + n]
        a3 = x[3 * delay : 3 * delay + n]
        code = (
            (a0 > a1).astype(np.int32) * 32
            + (a0 > a2).astype(np.int32) * 16
            + (a0 > a3).astype(np.int32) * 8
            + (a1 > a2).astype(np.int32) * 4
            + (a1 > a3).astype(np.int32) * 2
            + (a2 > a3).astype(np.int32)
        )
        cnt = np.bincount(code, minlength=64).astype(np.float64)
    cnt = cnt[cnt > 0]
    p = cnt / cnt.sum()
    return float(-np.sum(p * np.log(p)))


def _extract_one(wave: np.ndarray, probs: np.ndarray | None = None) -> tuple[list[str], np.ndarray]:
    x = np.asarray(wave, dtype=np.float64)
    raw_valid = np.isfinite(x) & (x >= 50.0) & (x <= 210.0)
    idx_v = np.flatnonzero(raw_valid)
    if idx_v.size == 0:
        filled = np.full(N, 140.0, dtype=np.float64)
    else:
        filled = np.interp(np.arange(N), idx_v, x[idx_v])

    # Iterative robust FIGO-like baseline (2-second downsampled median + trimmed refit)
    sec2 = filled.reshape(600, 8).mean(1)
    base_fast = np.repeat(median_filter(sec2, size=45, mode="nearest"), 8)   # 90 s
    base_med = np.repeat(median_filter(sec2, size=151, mode="nearest"), 8)   # 302 s
    # Mode/trimmed baseline using Task 2 baseline prob if available
    if probs is not None:
        bw = probs[0] * raw_valid
        if bw.sum() > 100:
            # Weighted median-like smooth baseline (60s avg)
            w_num = uniform_filter1d(bw * filled, 1201, mode="nearest")
            w_den = uniform_filter1d(bw, 1201, mode="nearest")
            base_t2 = np.where(w_den > 0.1, w_num / np.maximum(w_den, 0.1), base_med)
        else:
            base_t2 = base_med
    else:
        base_t2 = base_med
    # Use trimmed baseline (exclude > +15 or < -15 relative to med)
    quiet_m = raw_valid & (np.abs(filled - base_med) < 12.0)
    if quiet_m.sum() > 200:
        bq_num = uniform_filter1d(quiet_m * filled, 1201, mode="nearest")
        bq_den = uniform_filter1d(quiet_m.astype(np.float64), 1201, mode="nearest")
        baseline = np.where(bq_den > 0.1, bq_num / np.maximum(bq_den, 0.1), base_med)
    else:
        baseline = base_med

    res = filled - baseline
    out: dict[str, float] = {}

    # Global baseline drift & difference between fast/med/t2 baselines
    out["base_mean"] = float(baseline.mean())
    out["base_std"] = float(baseline.std())
    out["base_ptp"] = float(np.ptp(baseline))
    out["base_slope"] = float((baseline[2400:].mean() - baseline[:2400].mean()))
    out["base_fast_diff_std"] = float((base_fast - baseline).std())
    out["base_t2_diff_mean"] = float((base_t2 - baseline).mean())
    out["base_t2_diff_std"] = float((base_t2 - baseline).std())

    # Whole window, early/late 10-min, and four 5-min quarters
    _segment_features(x, raw_valid, filled, baseline, probs, "all", out)
    for tag, sl in (("h0", slice(0, 2400)), ("h1", slice(2400, 4800))):
        _segment_features(x[sl], raw_valid[sl], filled[sl], baseline[sl], None if probs is None else probs[:, sl], tag, out)
    # Differences between h1 and h0 (temporal trend!)
    for k in ("mean", "std", "iqr", "q95", "q5", "stv_ms", "d1_rms", "d4_rms",
              "fall8_area", "fall15_area", "rise8_area", "cov", "dc4", "ac4"):
        out[f"trend_{k}"] = out[f"h1_{k}"] - out[f"h0_{k}"]
    if probs is not None:
        for k in ("t2_dec_mean", "t2_acc_mean", "t2_dec_p95", "t2_dec_depth"):
            out[f"trend_{k}"] = out[f"h1_{k}"] - out[f"h0_{k}"]

    # 4 x 5-min quarters compact stats + max/min/std across quarters
    q_stds, q_means, q_f8, q_f15, q_t2d, q_stv, q_cov = [], [], [], [], [], [], []
    for qi in range(4):
        sl = slice(qi * 1200, (qi + 1) * 1200)
        vx = x[sl][raw_valid[sl]]
        qm = float(vx.mean()) if vx.size else 140.0
        qs_ = float(vx.std()) if vx.size else 0.0
        v_sl = raw_valid[sl]
        f8 = float(np.maximum(-res[sl] - 8.0, 0.0)[v_sl].mean()) if v_sl.any() else 0.0
        f15 = float(np.maximum(-res[sl] - 15.0, 0.0)[v_sl].mean()) if v_sl.any() else 0.0
        q_stds.append(qs_); q_means.append(qm); q_f8.append(f8); q_f15.append(f15)
        q_cov.append(float(raw_valid[sl].mean()))
        ep = (60000.0 / np.clip(filled[sl], 50.0, 210.0)).reshape(80, 15).mean(1)
        q_stv.append(float(np.abs(np.diff(ep)).mean()))
        out[f"q{qi}_mean"] = qm
        out[f"q{qi}_std"] = qs_
        out[f"q{qi}_f8"] = f8
        out[f"q{qi}_f15"] = f15
        out[f"q{qi}_stv"] = q_stv[-1]
        out[f"q{qi}_cov"] = q_cov[-1]
        if probs is not None:
            td = float(probs[2, sl].mean())
            ta = float(probs[1, sl].mean())
            q_t2d.append(td)
            out[f"q{qi}_t2_dec"] = td
            out[f"q{qi}_t2_acc"] = ta
    for nm, arr in (("std", q_stds), ("mean", q_means), ("f8", q_f8), ("f15", q_f15), ("stv", q_stv), ("cov", q_cov)):
        a_ = np.asarray(arr)
        out[f"qblk_{nm}_max"] = float(a_.max())
        out[f"qblk_{nm}_min"] = float(a_.min())
        out[f"qblk_{nm}_std"] = float(a_.std())
        out[f"qblk_{nm}_slope"] = float((3 * a_[3] + a_[2] - a_[1] - 3 * a_[0]) / 10.0)
    if probs is not None:
        a_ = np.asarray(q_t2d)
        out["qblk_t2d_max"] = float(a_.max())
        out["qblk_t2d_min"] = float(a_.min())
        out["qblk_t2d_std"] = float(a_.std())
        out["qblk_t2d_slope"] = float((3 * a_[3] + a_[2] - a_[1] - 3 * a_[0]) / 10.0)

    # 20 x 1-min LTV & episode fraction descriptors
    m_mat = filled.reshape(20, 240)
    m_v = raw_valid.reshape(20, 240)
    m_ok = m_v.mean(1) >= 0.7
    m_std = m_mat.std(1)[m_ok] if m_ok.any() else np.zeros(1)
    m_ptp = np.ptp(m_mat, axis=1)[m_ok] if m_ok.any() else np.zeros(1)
    m_iqr = (np.percentile(m_mat, 75, axis=1) - np.percentile(m_mat, 25, axis=1))[m_ok] if m_ok.any() else np.zeros(1)
    _safe_stats(m_std, "m1_std", out, (10, 50, 90, 95))
    _safe_stats(m_ptp, "m1_ptp", out, (10, 50, 90, 95))
    _safe_stats(m_iqr, "m1_iqr", out, (10, 50, 90, 95))
    out["m1_frac_lt5"] = float((m_ptp < 5.0).mean())
    out["m1_frac_gt15"] = float((m_ptp > 15.0).mean())
    out["m1_frac_gt25"] = float((m_ptp > 25.0).mean())
    out["m1_std_gt8"] = float((m_std > 8.0).mean())
    out["m1_std_gt10"] = float((m_std > 10.0).mean())
    out["m1_std_gt12"] = float((m_std > 12.0).mean())
    out["m1_std_lt3"] = float((m_std < 3.0).mean())
    # Last 5 minutes min/max/std vs first 15 minutes
    out["m1_ptp_late_ratio"] = float((m_ptp[-5:].mean() + 1.0) / (m_ptp[:15].mean() + 1.0)) if m_ptp.size >= 16 else 1.0

    # Event morphology on smoothed residual and Task 2 probs
    sm_res = uniform_filter1d(res, size=12, mode="nearest")  # 3s smooth
    _event_morphology(sm_res, raw_valid, sm_res <= -8.0, "ev_d8", out)
    _event_morphology(sm_res, raw_valid, sm_res <= -15.0, "ev_d15", out)
    _event_morphology(sm_res, raw_valid, sm_res >= 15.0, "ev_a15", out)
    if probs is not None:
        _event_morphology(sm_res, raw_valid, probs[2] >= 0.4, "ev_t2d4", out)
        _event_morphology(sm_res, raw_valid, probs[2] >= 0.6, "ev_t2d6", out)
        _event_morphology(sm_res, raw_valid, probs[1] >= 0.5, "ev_t2a5", out)

    # Native deduplicated update-grid physiology (eliminates zero-order hold bias!)
    nx, nv, stable = _native_updates(x, raw_valid)
    out["grid_stable"] = stable
    n_idx = np.flatnonzero(nv)
    nf = np.interp(np.arange(nx.size), n_idx, nx[n_idx]) if n_idx.size else np.full(nx.size, 140.0)
    med3 = median_filter(nf, size=3, mode="nearest")
    n_clean = nv & (np.abs(nf - med3) < 10.0)
    out["nat_spike_frac"] = float((nv & (~n_clean)).mean())
    for lag in (1, 2, 4, 8, 16, 32):
        ok_n = n_clean[lag:] & n_clean[:-lag]
        dn = nf[lag:] - nf[:-lag]
        dv = dn[ok_n] if ok_n.any() else np.zeros(1)
        out[f"nat_d{lag}_rms"] = float(np.sqrt(np.mean(dv * dv)))
        out[f"nat_d{lag}_abs"] = float(np.mean(np.abs(dv)))
        out[f"nat_d{lag}_flat"] = float((dv == 0).mean())
        out[f"nat_d{lag}_gt3"] = float((np.abs(dv) >= 3).mean())
        out[f"nat_d{lag}_gt5"] = float((np.abs(dv) >= 5).mean())
        out[f"nat_d{lag}_gt10"] = float((np.abs(dv) >= 10).mean())
        # Poincare SD1/SD2/asymmetry on native updates
        if lag in (1, 4, 16):
            sd1 = float(np.sqrt(0.5 * np.var(dv)))
            sd2 = float(np.sqrt(max(0.0, 2.0 * np.var(nf[n_clean] if n_clean.any() else nf) - 0.5 * np.var(dv))))
            out[f"nat_sd1_{lag}"] = sd1
            out[f"nat_sd2_{lag}"] = sd2
            out[f"nat_sd12_{lag}"] = sd1 / (sd2 + 1e-6)
            # Porta / Guzik asymmetry
            pos = dv[dv > 0]
            neg = dv[dv < 0]
            out[f"nat_porta_{lag}"] = float(neg.size / max(pos.size + neg.size, 1))
            out[f"nat_guzik_{lag}"] = float((pos * pos).sum() / max((dv * dv).sum(), 1e-6))

    # Nonlinear entropy & DFA & TKEO on native grid
    out["pe3_d1"] = _perm_entropy(nf, 3, 1)
    out["pe3_d2"] = _perm_entropy(nf, 3, 2)
    out["pe3_d4"] = _perm_entropy(nf, 3, 4)
    out["pe3_d8"] = _perm_entropy(nf, 3, 8)
    out["pe4_d2"] = _perm_entropy(nf, 4, 2)
    out["pe4_d4"] = _perm_entropy(nf, 4, 4)

    # DFA on 1 Hz resampled detrended series (1200 pts)
    s1 = filled.reshape(1200, 4).mean(1)
    cs = np.cumsum(s1 - s1.mean())
    scales = (8, 16, 32, 64, 128, 256)
    dfa_vals = []
    for sc in scales:
        seg = cs[: (cs.size // sc) * sc].reshape(-1, sc)
        t = np.linspace(-1.0, 1.0, sc)
        slp = (seg @ t) / (t @ t)
        rr_s = seg - seg.mean(1, keepdims=True) - slp[:, None] * t[None, :]
        val = float(np.log(np.sqrt(np.mean(rr_s * rr_s)) + 1e-6))
        dfa_vals.append(val)
        out[f"dfa_{sc}"] = val
    ls = np.log(np.asarray(scales))
    dv_arr = np.asarray(dfa_vals)
    out["dfa_alpha1"] = float(np.polyfit(ls[:3], dv_arr[:3], 1)[0])
    out["dfa_alpha2"] = float(np.polyfit(ls[3:], dv_arr[3:], 1)[0])
    out["dfa_alpha_all"] = float(np.polyfit(ls, dv_arr, 1)[0])

    # Teager-Kaiser Energy Operator (4 Hz filled & native)
    tk4 = np.abs(filled[1:-1] ** 2 - filled[:-2] * filled[2:])
    tkn = np.abs(nf[1:-1] ** 2 - nf[:-2] * nf[2:])
    out["tkeo4_log_mean"] = float(np.log1p(tk4.mean()))
    out["tkeo4_log_p95"] = float(np.log1p(np.percentile(tk4, 95)))
    out["tkeon_log_mean"] = float(np.log1p(tkn.mean()))
    out["tkeon_log_p95"] = float(np.log1p(np.percentile(tkn, 95)))

    # Spectral PSD (both whole-window 4 Hz AND native 1.82 Hz!)
    freqs4 = np.fft.rfftfreq(N, d=0.25)
    sp4 = np.abs(np.fft.rfft((filled - filled.mean()) * np.hanning(N))) ** 2
    bands4 = (
        (0.001, 0.005), (0.005, 0.015), (0.015, 0.033), (0.033, 0.083),
        (0.083, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 0.80),
        (0.80, 1.20), (1.20, 2.00),
    )
    tot4 = float(sp4[(freqs4 >= 0.001) & (freqs4 <= 2.0)].sum()) + 1e-9
    b_pows = []
    for bi, (lo, hi) in enumerate(bands4):
        bp = float(sp4[(freqs4 >= lo) & (freqs4 < hi)].sum())
        b_pows.append(bp)
        out[f"sp4_log_{bi}"] = float(np.log1p(bp))
        out[f"sp4_rel_{bi}"] = bp / tot4
    # Spectral entropy & sinusoidal peakiness
    sp_m = (freqs4 >= 0.002) & (freqs4 <= 1.0)
    sp_p = sp4[sp_m] / (sp4[sp_m].sum() + 1e-9)
    out["sp4_entropy"] = float(-np.sum(sp_p * np.log(sp_p + 1e-12)))
    out["sp4_centroid"] = float(np.dot(freqs4[sp_m], sp_p))
    sin_m = (freqs4 >= 0.033) & (freqs4 <= 0.083)
    out["sp4_sin_peak_ratio"] = float(sp4[sin_m].max() / (sp4[sin_m].sum() + 1e-9))

    # Native spectral bands (removes sample-hold alias!)
    fn = np.fft.rfftfreq(nf.size, d=1200.0 / nf.size)
    spn = np.abs(np.fft.rfft((nf - nf.mean()) * np.hanning(nf.size))) ** 2
    for bi, (lo, hi) in enumerate(((0.003, 0.03), (0.03, 0.08), (0.08, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 0.90))):
        bp = float(spn[(fn >= lo) & (fn < hi)].sum())
        out[f"spn_log_{bi}"] = float(np.log1p(bp))

    # Multi-scale jump counts (valid neighbors only)
    d1 = np.abs(np.diff(filled))[raw_valid[1:] & raw_valid[:-1]]
    if d1.size == 0:
        d1 = np.zeros(1)
    for thr in (1, 2, 3, 5, 8, 12, 20, 30):
        out[f"jump_{thr}"] = float((d1 >= thr).mean())
    out["d1_flat"] = float((d1 == 0).mean())

    # Gap run-length stats
    for tag, msk in (("zero", x == 0), ("bad", ~raw_valid)):
        ts, mx, c15, mn_ = _run_stats(msk, 0.25)
        out[f"gap_{tag}_sum"] = ts
        out[f"gap_{tag}_max"] = mx
        out[f"gap_{tag}_c15"] = c15
        out[f"gap_{tag}_mean"] = mn_

    # Missingness count in each half vs difference
    out["gap_h1_minus_h0"] = float((~raw_valid[2400:]).mean() - (~raw_valid[:2400]).mean())
    # Autocorrelation on detrended residual
    r0 = res - res.mean()
    denom = float(np.dot(r0, r0)) + 1e-6
    for lag in (4, 16, 40, 120, 240, 480):
        out[f"acf_{lag}"] = float(np.dot(r0[lag:], r0[:-lag]) / denom)

    # First-order difference of Task 2 probs (volatility of segmentation state)
    if probs is not None:
        dp = np.abs(np.diff(probs[:, ::4], axis=1)).mean(1)
        out["t2_vol_base"] = float(dp[0])
        out["t2_vol_acc"] = float(dp[1])
        out["t2_vol_dec"] = float(dp[2])
        # Decel followed by low variability (next 60s)
        dec_m = probs[2] >= 0.5
        if dec_m.any():
            after = np.convolve(dec_m.astype(np.float64), np.r_[np.zeros(240), np.ones(240)], mode="same") > 0
            after &= (~dec_m) & raw_valid
            out["t2_post_dec_std"] = float(res[after].std()) if after.sum() > 20 else 0.0
            out["t2_post_dec_mean"] = float((filled[after] - baseline[after]).mean()) if after.sum() > 20 else 0.0
        else:
            out["t2_post_dec_std"] = 0.0
            out["t2_post_dec_mean"] = 0.0
        # Decel-free segment baseline std (captures baseline variability cleanly!)
        clean_b = raw_valid & (probs[0] >= 0.7)
        if clean_b.sum() > 100:
            out["t2_clean_b_std"] = float(res[clean_b].std())
            out["t2_clean_b_mean"] = float(x[clean_b].mean())
            out["t2_clean_b_d4"] = float(np.abs(np.diff(filled[::4])[clean_b[4::4] & clean_b[:-4:4]]).mean()) if (clean_b[4::4] & clean_b[:-4:4]).any() else 0.0
        else:
            out["t2_clean_b_std"] = 0.0
            out["t2_clean_b_mean"] = out["all_mean"]
            out["t2_clean_b_d4"] = 0.0

    # Key interaction ratios (amplitude-normalized / phase-agnostic)
    sd_all = out["all_std"]
    mu_all = out["all_mean"]
    out["int_f8_per_std"] = out["all_fall8_area"] / (sd_all + 0.5)
    out["int_f15_per_std"] = out["all_fall15_area"] / (sd_all + 0.5)
    out["int_dc_minus_ac4"] = out["all_dc4"] - out["all_ac4"]
    out["int_f8_minus_r8"] = out["all_fall8_area"] - out["all_rise8_area"]
    out["int_tachy_x_std"] = max(mu_all - 150.0, 0.0) * sd_all

    keys = list(out.keys())
    vals = np.array([out[k] for k in keys], dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    return keys, vals


def _worker(args):
    start, end, waves_path, seg_path = args
    waves = np.load(waves_path, mmap_mode="r")
    seg = np.load(seg_path, mmap_mode="r") if seg_path else None
    rows = []
    names = None
    for i in range(start, end):
        k, v = _extract_one(waves[i], None if seg is None else seg[i].astype(np.float64))
        if names is None:
            names = k
        rows.append(v)
    return start, end, names, np.vstack(rows)


def build_cache(
    waves_path: str = "D:/codabench/team/runs/task3/train.waves.npy",
    seg_path: str | None = "D:/codabench/team/runs/task3/upgrade/seg.npy",
    out_path: str = "D:/codabench/task3_next/clinical_feats.npz",
    workers: int = 8,
    chunk: int = 512,
) -> None:
    import multiprocessing as mp
    import time

    t0 = time.time()
    n = np.load(waves_path, mmap_mode="r").shape[0]
    tasks = [(s, min(n, s + chunk), waves_path, seg_path) for s in range(0, n, chunk)]
    out_arr = None
    names = None
    with mp.Pool(processes=workers) as pool:
        for done, (s, e, k, mat) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if out_arr is None:
                names = k
                out_arr = np.empty((n, len(names)), dtype=np.float32)
            out_arr[s:e] = mat
            if done % 10 == 0 or done == len(tasks):
                print(f"[{time.time()-t0:5.1f}s] {done}/{len(tasks)} chunks ({out_arr.shape[1]} feats)", flush=True)
    np.savez_compressed(out_path, X=out_arr, names=np.asarray(names))
    print(f"Saved {out_path} shape={out_arr.shape} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    build_cache()
