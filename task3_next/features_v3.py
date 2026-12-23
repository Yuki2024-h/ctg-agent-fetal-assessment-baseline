"""V3 Micro-Burst & Volatility-of-Volatility features targeting HARD FN (quiet-looking) traces!

Discovered by hunting inside hard FN (y=1, p_teacher<0.25) vs matched TN (y=0, p_teacher<0.25):
- msd_std (std of 1-min std): AUC=0.5892
- msd_max (max 1-min std): AUC=0.5766
- ad_ge8 (sharp 0.25s jump >= 8 bpm): AUC=0.5540
Also adds top-k order statistics of 15s/30s/60s/90s/120s blocks, burstiness CV, excess kurtosis,
quiet-conditioned excursions, and rapid dip-and-rebound detectors!
"""

from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
from scipy.ndimage import median_filter

N = 4800
WAVES_PATH = "D:/codabench/team/runs/task3/train.waves.npy"
SEG_PATH = "D:/codabench/team/runs/task3/upgrade/seg.npy"
OUT_PATH = "D:/codabench/task3_next/features_v3.npz"


def _block_volofvol(f: np.ndarray, v: np.ndarray, win: int, prefix: str, out: dict[str, float]) -> None:
    nb = N // win
    b = f[: nb * win].reshape(nb, win)
    vb = v[: nb * win].reshape(nb, win)
    ok = vb.mean(1) >= 0.65
    if ok.sum() < 4:
        ok = np.ones(nb, dtype=bool)
    bo = b[ok]
    sd = bo.std(1)
    ptp = np.ptp(bo, axis=1)
    mu = bo.mean(1)
    # Volatility of volatility (std, CV, skew, kurt, top-1/2/3/5, max/median!)
    s_sorted = np.sort(sd)
    p_sorted = np.sort(ptp)
    s_mu = float(sd.mean())
    s_sd = float(sd.std())
    s_med = max(float(np.median(sd)), 0.2)
    out[f"{prefix}_sd_std"] = s_sd
    out[f"{prefix}_sd_cv"] = s_sd / max(s_mu, 0.2)
    out[f"{prefix}_sd_max"] = float(s_sorted[-1])
    out[f"{prefix}_sd_top2"] = float(s_sorted[-2:].mean()) if s_sorted.size >= 2 else float(s_sorted[-1])
    out[f"{prefix}_sd_top3"] = float(s_sorted[-3:].mean()) if s_sorted.size >= 3 else float(s_sorted[-1])
    out[f"{prefix}_sd_top5"] = float(s_sorted[-5:].mean()) if s_sorted.size >= 5 else float(s_sorted[-1])
    out[f"{prefix}_sd_p95"] = float(np.percentile(sd, 95))
    out[f"{prefix}_sd_p90"] = float(np.percentile(sd, 90))
    out[f"{prefix}_sd_p10"] = float(np.percentile(sd, 10))
    out[f"{prefix}_sd_burst"] = float(s_sorted[-1]) / s_med
    out[f"{prefix}_sd_skew"] = float(np.mean(((sd - s_mu) / max(s_sd, 0.2)) ** 3))
    out[f"{prefix}_sd_kurt"] = float(np.mean(((sd - s_mu) / max(s_sd, 0.2)) ** 4))
    out[f"{prefix}_sd_log_sum"] = float(np.mean(np.log1p(sd)))
    out[f"{prefix}_sd_sq_mean"] = float(np.mean(sd * sd))
    out[f"{prefix}_sd_cube_mean"] = float(np.mean(sd * sd * sd)) ** (1.0 / 3.0)
    # Range vol-of-vol
    out[f"{prefix}_ptp_std"] = float(ptp.std())
    out[f"{prefix}_ptp_max"] = float(p_sorted[-1])
    out[f"{prefix}_ptp_top3"] = float(p_sorted[-3:].mean()) if p_sorted.size >= 3 else float(p_sorted[-1])
    out[f"{prefix}_ptp_p95"] = float(np.percentile(ptp, 95))
    out[f"{prefix}_ptp_burst"] = float(p_sorted[-1]) / max(float(np.median(ptp)), 0.5)
    # Block-mean drift / std
    out[f"{prefix}_mu_std"] = float(mu.std())
    out[f"{prefix}_mu_max"] = float(mu.max())
    out[f"{prefix}_mu_min"] = float(mu.min())
    out[f"{prefix}_mu_ptp"] = float(mu.max() - mu.min())
    # Soft counts of "active micro-burst" blocks
    for thr in (4.0, 6.0, 8.0, 10.0, 12.0, 16.0):
        out[f"{prefix}_sd_gt{int(thr)}"] = float((sd > thr).mean())
    # Late-half vs early-half burst energy!
    mid = max(1, sd.size // 2)
    out[f"{prefix}_sd_h1_max"] = float(sd[mid:].max())
    out[f"{prefix}_sd_h0_max"] = float(sd[:mid].max())
    out[f"{prefix}_sd_h1_std"] = float(sd[mid:].std())
    out[f"{prefix}_sd_h0_std"] = float(sd[:mid].std())
    # Time-weighted high-order std (MIL soft-max leaning toward end of trace!)
    tw = np.linspace(0.5, 1.5, sd.size)
    out[f"{prefix}_sd_lse"] = float(np.log(np.mean(np.exp(np.clip(sd * 0.4, 0, 15)) * tw)))
    # Fraction of abrupt inter-block jumps in variability!
    if sd.size >= 3:
        dsd = np.abs(np.diff(sd))
        out[f"{prefix}_dsd_max"] = float(dsd.max())
        out[f"{prefix}_dsd_mean"] = float(dsd.mean())
        out[f"{prefix}_dsd_p90"] = float(np.percentile(dsd, 90))
    else:
        out[f"{prefix}_dsd_max"] = 0.0
        out[f"{prefix}_dsd_mean"] = 0.0
        out[f"{prefix}_dsd_p90"] = 0.0


def _extract_v3(wave: np.ndarray, probs: np.ndarray) -> tuple[list[str], np.ndarray]:
    x = np.asarray(wave, dtype=np.float64)
    v = np.isfinite(x) & (x >= 50.0) & (x <= 210.0)
    if v.any():
        iv = np.flatnonzero(v)
        f = np.interp(np.arange(N), iv, x[iv])
    else:
        f = np.full(N, 140.0)
    out: dict[str, float] = {}

    # 1. Volatility-of-volatility across 15s, 30s, 60s, 120s, 180s blocks!
    for tag, win in (("b15s", 60), ("b30s", 120), ("b60s", 240), ("b120s", 480), ("b180s", 720)):
        _block_volofvol(f, v, win, tag, out)

    # 2. Sharp beat-to-beat jump spectrum (valid adjacent pairs ONLY!)
    d1 = np.abs(np.diff(f))[v[1:] & v[:-1]]
    if d1.size == 0:
        d1 = np.zeros(1)
    for thr in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25):
        out[f"ad_ge{thr}"] = float((d1 >= thr).mean())
    out["ad_max"] = float(d1.max())
    out["ad_p995"] = float(np.percentile(d1, 99.5))
    out["ad_p999"] = float(np.percentile(d1, 99.9))
    out["ad_top20_mean"] = float(np.sort(d1)[-20:].mean())
    out["ad_kurt"] = float(np.mean((d1 / max(d1.std(), 0.2)) ** 4))
    # Signed sharp drops vs sharp rises (asymmetry!)
    ds = np.diff(f)[v[1:] & v[:-1]]
    if ds.size == 0:
        ds = np.zeros(1)
    for thr in (4, 6, 8, 12):
        out[f"drop_ge{thr}"] = float((ds <= -thr).mean())
        out[f"rise_ge{thr}"] = float((ds >= thr).mean())
    out["drop_min"] = float(ds.min())
    out["rise_max"] = float(ds.max())

    # 3. Same sharp jumps at 1s (lag=4) and 2s (lag=8) and 5s (lag=20)
    for lag in (4, 8, 20):
        dl = f[lag:] - f[:-lag]
        ok = v[lag:] & v[:-lag]
        dv = dl[ok] if ok.any() else np.zeros(1)
        ad = np.abs(dv)
        out[f"l{lag}_p99"] = float(np.percentile(ad, 99))
        out[f"l{lag}_top15"] = float(np.sort(ad)[-15:].mean())
        out[f"l{lag}_neg_p99"] = float(np.percentile(np.maximum(-dv, 0), 99))
        out[f"l{lag}_pos_p99"] = float(np.percentile(np.maximum(dv, 0), 99))
        out[f"l{lag}_std_blocks"] = float(ad[: (ad.size // 240) * 240].reshape(-1, 240).std(1).mean()) if ad.size >= 240 else 0.0
        out[f"l{lag}_max_blocks"] = float(ad[: (ad.size // 240) * 240].reshape(-1, 240).mean(1).max()) if ad.size >= 240 else 0.0

    # 4. Quiet-conditioned micro-dips relative to local 2-min median baseline!
    sec2 = f.reshape(600, 8).mean(1)
    bl = np.repeat(median_filter(sec2, size=61, mode="nearest"), 8)
    rs = f - bl
    # 1-min block min/max residual
    rm = rs.reshape(20, 240)
    r_min = rm.min(1)
    r_max = rm.max(1)
    out["res1m_min_min"] = float(r_min.min())
    out["res1m_min_top3"] = float(np.sort(r_min)[:3].mean())
    out["res1m_min_std"] = float(r_min.std())
    out["res1m_max_max"] = float(r_max.max())
    out["res1m_max_std"] = float(r_max.std())
    # Task 2 decel volatility-of-volatility over 1-min & 30s blocks
    for tag, win in (("t2b30s", 120), ("t2b60s", 240)):
        pd_ = probs[2].reshape(-1, win).mean(1)
        pa_ = probs[1].reshape(-1, win).mean(1)
        pd_x = probs[2].reshape(-1, win).max(1)
        out[f"{tag}_d_std"] = float(pd_.std())
        out[f"{tag}_d_max"] = float(pd_.max())
        out[f"{tag}_d_top3"] = float(np.sort(pd_)[-3:].mean())
        out[f"{tag}_d_burst"] = float(pd_.max()) / max(float(np.median(pd_)), 0.005)
        out[f"{tag}_dx_std"] = float(pd_x.std())
        out[f"{tag}_dx_top3"] = float(np.sort(pd_x)[-3:].mean())
        out[f"{tag}_a_std"] = float(pa_.std())
        out[f"{tag}_a_max"] = float(pa_.max())

    # 5. Generalized Hölder / norm ratios (sensitive to isolated bursts inside flat traces!)
    rv = np.abs(rs[v]) if v.any() else np.zeros(1)
    for p_norm in (0.5, 1.0, 2.0, 4.0, 8.0):
        out[f"res_Lp{str(p_norm).replace('.','p')}"] = float(np.mean(rv ** p_norm) ** (1.0 / p_norm))
    out["res_L8_over_L1"] = out["res_Lp8p0"] / max(out["res_Lp1p0"], 0.1)
    out["res_L4_over_L1"] = out["res_Lp4p0"] / max(out["res_Lp1p0"], 0.1)
    out["res_L8_over_L2"] = out["res_Lp8p0"] / max(out["res_Lp2p0"], 0.1)
    # Negative-only Lp norms!
    rn = np.maximum(-rs[v], 0.0) if v.any() else np.zeros(1)
    for p_norm in (1.0, 2.0, 4.0, 8.0):
        out[f"neg_Lp{int(p_norm)}"] = float(np.mean(rn ** p_norm) ** (1.0 / p_norm))
    out["neg_L8_over_L1"] = out["neg_Lp8"] / max(out["neg_Lp1"], 0.1)

    keys = list(out.keys())
    vals = np.array([out[k] for k in keys], dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    return keys, vals


def _worker(args):
    s, e = args
    waves = np.load(WAVES_PATH, mmap_mode="r")
    seg = np.load(SEG_PATH, mmap_mode="r")
    names, rows = None, []
    for i in range(s, e):
        k, v = _extract_v3(waves[i], seg[i].astype(np.float64))
        if names is None:
            names = k
        rows.append(v)
    return s, e, names, np.vstack(rows)


def main():
    t0 = time.time()
    n = np.load(WAVES_PATH, mmap_mode="r").shape[0]
    tasks = [(s, min(n, s + 512)) for s in range(0, n, 512)]
    out_arr, names = None, None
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
