"""V2 high-signal sliding-window, Haar-wavelet, Poincaré-SD2, and robust-variability features.

Strictly single-window (4800,) FHR + optional (3, 4800) Task 2 probs.
Targets the #1 gain drivers found in V1: multi-scale max/q90 local std, SD2, trimmed variability,
dyadic Haar detail negative/positive tail energies, and burst/regime episodes.
"""

from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

N = 4800
WAVES_PATH = "D:/codabench/team/runs/task3/train.waves.npy"
SEG_PATH = "D:/codabench/team/runs/task3/upgrade/seg.npy"
OUT_PATH = "D:/codabench/task3_next/features_v2.npz"


def _slide_stats(arr: np.ndarray, valid: np.ndarray, win_pts: int, step_pts: int, prefix: str, out: dict[str, float]) -> None:
    # Fast sliding blocks via strided views
    m = (arr.size - win_pts) // step_pts + 1
    idx = np.arange(win_pts)[None, :] + (np.arange(m) * step_pts)[:, None]
    blk = arr[idx]
    vb = valid[idx]
    ok = vb.mean(axis=1) >= 0.65
    if ok.sum() < 2:
        ok = np.ones(m, dtype=bool)
    b_ok = blk[ok]
    mu = b_ok.mean(axis=1)
    sd = b_ok.std(axis=1)
    ptp = np.ptp(b_ok, axis=1)
    iqr = np.percentile(b_ok, 75, axis=1) - np.percentile(b_ok, 25, axis=1)
    # Robust trimmed std (5-95%!)
    p95 = np.percentile(b_ok, 95, axis=1)
    p05 = np.percentile(b_ok, 5, axis=1)
    rng90 = p95 - p05
    # Poincare lag-4 SD2 inside each block!
    d4 = b_ok[:, 4:] - b_ok[:, :-4]
    var_b = np.var(b_ok, axis=1)
    var_d = np.var(d4, axis=1)
    sd1 = np.sqrt(0.5 * var_d)
    sd2 = np.sqrt(np.maximum(2.0 * var_b - 0.5 * var_d, 0.0))

    for nm, v in (("mu", mu), ("sd", sd), ("ptp", ptp), ("iqr", iqr), ("rng90", rng90), ("sd1", sd1), ("sd2", sd2)):
        out[f"{prefix}_{nm}_max"] = float(v.max())
        out[f"{prefix}_{nm}_p90"] = float(np.percentile(v, 90))
        out[f"{prefix}_{nm}_p75"] = float(np.percentile(v, 75))
        out[f"{prefix}_{nm}_med"] = float(np.median(v))
        out[f"{prefix}_{nm}_min"] = float(v.min())
        out[f"{prefix}_{nm}_std"] = float(v.std())
        if v.size >= 4:
            # Linear slope across time (captures worsening!)
            t = np.linspace(-1.0, 1.0, v.size)
            out[f"{prefix}_{nm}_slope"] = float(np.dot(v - v.mean(), t) / (np.dot(t, t) + 1e-6))
            # Late quarter minus early quarter
            q = max(1, v.size // 4)
            out[f"{prefix}_{nm}_late_early"] = float(v[-q:].mean() - v[:q].mean())
        else:
            out[f"{prefix}_{nm}_slope"] = 0.0
            out[f"{prefix}_{nm}_late_early"] = 0.0
    # Burst fraction above clinical thresholds
    for thr in (6.0, 8.0, 10.0, 12.0, 15.0):
        out[f"{prefix}_sd_gt{int(thr)}"] = float((sd > thr).mean())
    for thr in (8.0, 11.0, 14.0, 18.0):
        out[f"{prefix}_sd2_gt{int(thr)}"] = float((sd2 > thr).mean())
    out[f"{prefix}_mu_gt155"] = float((mu > 155.0).mean())
    out[f"{prefix}_mu_gt160"] = float((mu > 160.0).mean())
    out[f"{prefix}_mu_lt115"] = float((mu < 115.0).mean())
    # Position of peak variability & peak SD2 (recency!)
    out[f"{prefix}_sd_argmax"] = float(np.argmax(sd) / max(sd.size - 1, 1))
    out[f"{prefix}_sd2_argmax"] = float(np.argmax(sd2) / max(sd2.size - 1, 1))


def _max_run(mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return float((edges[1::2] - edges[::2]).max())


def _extract_v2(wave: np.ndarray, probs: np.ndarray | None) -> tuple[list[str], np.ndarray]:
    x = np.asarray(wave, dtype=np.float64)
    v = np.isfinite(x) & (x >= 50.0) & (x <= 210.0)
    if v.any():
        iv = np.flatnonzero(v)
        f = np.interp(np.arange(N), iv, x[iv])
    else:
        f = np.full(N, 140.0)
    out: dict[str, float] = {}

    # 1. Multi-scale sliding-window distributions (2m, 4m, 5m, 6m, 8m, 10m!)
    _slide_stats(f, v, 480, 120, "sw2m", out)   # 2-min win, 30s stride
    _slide_stats(f, v, 960, 120, "sw4m", out)   # 4-min win, 30s stride
    _slide_stats(f, v, 1200, 120, "sw5m", out)  # 5-min win, 30s stride
    _slide_stats(f, v, 1920, 240, "sw8m", out)  # 8-min win, 60s stride
    _slide_stats(f, v, 2400, 240, "sw10m", out) # 10-min win, 60s stride

    # 2. Multi-scale Dyadic Haar Wavelet detail coefficients (asymmetric neg/pos tails!)
    # Exact orthogonal Haar from 0.5s up to 128s (scales 2..512 samples)
    cur = f.copy()
    vcur = v.astype(np.float64)
    for sc in range(1, 10):
        L2 = (cur.size // 2) * 2
        a = 0.5 * (cur[:L2:2] + cur[1:L2:2])
        d = 0.5 * (cur[1:L2:2] - cur[:L2:2])
        va = (vcur[:L2:2] + vcur[1:L2:2]) >= 1.5
        dv = d[va] if va.any() else np.zeros(1)
        ad = np.abs(dv)
        out[f"haar{sc}_rms"] = float(np.sqrt(np.mean(dv * dv)))
        out[f"haar{sc}_p90"] = float(np.percentile(ad, 90))
        out[f"haar{sc}_p98"] = float(np.percentile(ad, 98))
        out[f"haar{sc}_max"] = float(ad.max())
        out[f"haar{sc}_neg_rms"] = float(np.sqrt(np.mean(np.maximum(-dv, 0.0) ** 2)))
        out[f"haar{sc}_pos_rms"] = float(np.sqrt(np.mean(np.maximum(dv, 0.0) ** 2)))
        out[f"haar{sc}_neg_max"] = float(np.maximum(-dv, 0.0).max())
        out[f"haar{sc}_skew"] = float(np.mean((dv / max(dv.std(), 0.2)) ** 3))
        out[f"haar{sc}_kurt"] = float(np.mean((dv / max(dv.std(), 0.2)) ** 4))
        # Late half vs early half energy!
        mid = max(1, d.size // 2)
        out[f"haar{sc}_late_ratio"] = float((np.mean(d[mid:] ** 2) + 1e-4) / (np.mean(d[:mid] ** 2) + 1e-4))
        # Energy entropy
        e = dv * dv + 1e-9
        ep = e / e.sum()
        out[f"haar{sc}_ent"] = float(-np.sum(ep * np.log(ep))) / max(np.log(e.size), 1.0)
        cur = a
        vcur = va.astype(np.float64)

    # 3. Full Poincaré SD1/SD2/Asymmetry on 4Hz across lags 1..256 (remember lag-4 SD2 = 0.8172 late!)
    var_f = float(np.var(f))
    for lag in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        dl = f[lag:] - f[:-lag]
        ok = v[lag:] & v[:-lag]
        dv = dl[ok] if ok.any() else np.zeros(1)
        vd = float(np.var(dv))
        sd1 = float(np.sqrt(0.5 * vd))
        sd2 = float(np.sqrt(max(2.0 * var_f - 0.5 * vd, 0.0)))
        out[f"p4_sd1_{lag}"] = sd1
        out[f"p4_sd2_{lag}"] = sd2
        out[f"p4_sd12_{lag}"] = sd1 / (sd2 + 1e-6)
        # Early vs late half SD2!
        mid = N // 2
        if lag < mid - 10:
            vh0, vh1 = float(np.var(f[:mid])), float(np.var(f[mid:]))
            vd0, vd1 = float(np.var(f[lag:mid] - f[: mid - lag])), float(np.var(f[mid + lag :] - f[mid:-lag]))
            out[f"p4_sd2_h0_{lag}"] = float(np.sqrt(max(2.0 * vh0 - 0.5 * vd0, 0.0)))
            out[f"p4_sd2_h1_{lag}"] = float(np.sqrt(max(2.0 * vh1 - 0.5 * vd1, 0.0)))
            out[f"p4_sd2_diff_{lag}"] = out[f"p4_sd2_h1_{lag}"] - out[f"p4_sd2_h0_{lag}"]

    # 4. Exact Baseline-Relative Excursions across 4 baseline widths (1m, 2.5m, 5m, 10m) & quiet/active interactions
    sec2 = f.reshape(600, 8).mean(1)
    for tag, bw in (("b60", 31), ("b150", 75), ("b300", 151), ("b600", 301)):
        bl = np.repeat(median_filter(sec2, size=bw, mode="nearest"), 8)
        rs = f - bl
        # Area, weighted late-time area, max depth, top-3% mean depth, contiguous run lengths!
        tw = np.linspace(0.5, 1.5, N)
        neg = np.maximum(-rs, 0.0) * v
        pos = np.maximum(rs, 0.0) * v
        out[f"{tag}_neg_mean"] = float(neg.mean())
        out[f"{tag}_neg_tw_mean"] = float((neg * tw).mean())
        out[f"{tag}_pos_mean"] = float(pos.mean())
        out[f"{tag}_neg_p95"] = float(np.percentile(neg[v], 95)) if v.any() else 0.0
        out[f"{tag}_neg_p99"] = float(np.percentile(neg[v], 99)) if v.any() else 0.0
        out[f"{tag}_neg_q97_mean"] = float(np.sort(neg)[-144:].mean())
        out[f"{tag}_neg_run6"] = _max_run(v & (rs <= -6.0)) * 0.25
        out[f"{tag}_neg_run10"] = _max_run(v & (rs <= -10.0)) * 0.25
        out[f"{tag}_neg_run15"] = _max_run(v & (rs <= -15.0)) * 0.25
        out[f"{tag}_pos_run15"] = _max_run(v & (rs >= 15.0)) * 0.25
        # Soft exceedance for smooth shallow dips (crucial for quiet traces!)
        for d in (4, 6, 10, 14, 18):
            out[f"{tag}_soft_f{d}"] = float(np.mean(np.log1p(np.exp((-rs[v] - d) * 0.5)))) if v.any() else 0.0

    # 5. Robust trimmed global & local variability (separates artifact spikes from physiological variability!)
    fv = f[v] if v.any() else f
    p01, p02, p05, p10, p90, p95, p98, p99 = np.percentile(fv, [1, 2, 5, 10, 90, 95, 98, 99])
    for lo, hi, nm in ((p01, p99, "t98"), (p02, p98, "t96"), (p05, p95, "t90"), (p10, p90, "t80")):
        sub = fv[(fv >= lo) & (fv <= hi)]
        out[f"rstd_{nm}"] = float(sub.std()) if sub.size else 0.0
    out["rstd_tail_ratio"] = float(fv.std() / (out["rstd_t90"] + 0.2))
    out["rstd_spike_gap"] = float(fv.std() - out["rstd_t96"])
    # Winsorized bpm level crossings (count of excursions across baseline +- 5, 8, 12, 15!)
    med = float(np.median(fv))
    sm = uniform_filter1d(f - med, 20, mode="nearest")  # 5s smooth
    for thr in (3, 5, 8, 12, 15):
        out[f"cross_neg_{thr}"] = float(np.sum((sm[:-1] > -thr) & (sm[1:] <= -thr)))
        out[f"cross_pos_{thr}"] = float(np.sum((sm[:-1] < thr) & (sm[1:] >= thr)))

    # 6. Task 2 Probability Sliding-Window Max/P90/Slope & Joint Decel-Variability!
    if probs is not None:
        pd_ = probs[2]
        pa_ = probs[1]
        for tag, win in (("2m", 480), ("5m", 1200)):
            m = (N - win) // 120 + 1
            idx = np.arange(win)[None, :] + (np.arange(m) * 120)[:, None]
            d_m = pd_[idx].mean(1)
            a_m = pa_[idx].mean(1)
            d_x = pd_[idx].max(1)
            out[f"t2sw{tag}_dec_max"] = float(d_m.max())
            out[f"t2sw{tag}_dec_p90"] = float(np.percentile(d_m, 90))
            out[f"t2sw{tag}_dec_std"] = float(d_m.std())
            out[f"t2sw{tag}_dec_argmax"] = float(np.argmax(d_m) / max(d_m.size - 1, 1))
            out[f"t2sw{tag}_dec_pkmax"] = float(d_x.max())
            out[f"t2sw{tag}_acc_max"] = float(a_m.max())
            out[f"t2sw{tag}_acc_min"] = float(a_m.min())
            out[f"t2sw{tag}_da_ratio"] = float((d_m.mean() + 0.01) / (a_m.mean() + 0.01))
            t = np.linspace(-1.0, 1.0, d_m.size)
            out[f"t2sw{tag}_dec_slope"] = float(np.dot(d_m - d_m.mean(), t) / (np.dot(t, t) + 1e-6))
        # Decel-weighted FHR & std
        dw = pd_ * v
        if dw.sum() > 20:
            out["t2_dec_fhr_mean"] = float(np.dot(dw, f) / dw.sum())
            out["t2_dec_fhr_min"] = float(np.percentile(f[v & (pd_ >= 0.3)], 5)) if (v & (pd_ >= 0.3)).any() else med
        else:
            out["t2_dec_fhr_mean"] = med
            out["t2_dec_fhr_min"] = med
        # Time-weighted decel prob (emphasize end of 20-min window!)
        tw = np.linspace(0.2, 1.8, N)
        out["t2_dec_time_w"] = float((pd_ * tw).mean())
        out["t2_acc_time_w"] = float((pa_ * tw).mean())
        # Probability log-odds summary
        d_log = np.log(np.clip(pd_, 1e-4, 1 - 1e-4) / np.clip(1 - pd_, 1e-4, 1 - 1e-4))
        out["t2_dec_lo_mean"] = float(d_log.mean())
        out["t2_dec_lo_p90"] = float(np.percentile(d_log, 90))
        out["t2_dec_lo_max"] = float(d_log.max())

    # 7. Raw missingness burstiness (Fano factor over 1m bins)
    miss_1m = (~v).reshape(20, 240).sum(1).astype(np.float64)
    out["miss_fano"] = float(miss_1m.var() / (miss_1m.mean() + 1e-3))
    out["miss_max_1m"] = float(miss_1m.max() / 240.0)
    out["miss_late_minus_early"] = float(miss_1m[10:].mean() - miss_1m[:10].mean()) / 240.0
    out["miss_bins_gt5pct"] = float((miss_1m > 12).mean())

    keys = list(out.keys())
    vals = np.array([out[k] for k in keys], dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    return keys, vals


def _worker(args):
    s, e = args
    waves = np.load(WAVES_PATH, mmap_mode="r")
    seg = np.load(SEG_PATH, mmap_mode="r")
    names = None
    rows = []
    for i in range(s, e):
        k, v = _extract_v2(waves[i], seg[i].astype(np.float64))
        if names is None:
            names = k
        rows.append(v)
    return s, e, names, np.vstack(rows)


def main():
    t0 = time.time()
    n = np.load(WAVES_PATH, mmap_mode="r").shape[0]
    tasks = [(s, min(n, s + 512)) for s in range(0, n, 512)]
    out_arr = None
    names = None
    with mp.Pool(processes=6) as pool:
        for done, (s, e, k, mat) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if out_arr is None:
                names = k
                out_arr = np.empty((n, len(names)), dtype=np.float32)
            out_arr[s:e] = mat
            if done % 10 == 0 or done == len(tasks):
                print(f"[{time.time()-t0:5.1f}s] {done}/{len(tasks)} ({out_arr.shape[1]} feats)", flush=True)
    np.savez_compressed(OUT_PATH, X=out_arr, names=np.asarray(names))
    print(f"Saved {OUT_PATH} shape={out_arr.shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
