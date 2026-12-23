"""Extract strictly phase-free V1+V2+V3+BlockMu+Task1-artifact features for any (N, 4800) FHR + (N, 3, 4800) Task2 probs.

Completely standalone inference-ready function `extract_matrix(waves, probs2, n_jobs=6)` so the
exact same code runs on Task 3, Task 4 clean, Task 4 simulated Task 1, and real Task 1-reconstructed FHR!
Zero record IDs, zero UC, zero phase/cadence tricks, zero official Task 3 checkpoints.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\codabench\task3_next")
from clinical_features import _extract_one  # noqa: E402
from features_v2 import _extract_v2  # noqa: E402
from features_v3 import _extract_v3  # noqa: E402
from train_v3_fs_and_tune import extra_block_mu_feats  # noqa: E402


def _flow_artifact_feats(waves: np.ndarray, probs: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Fast vectorized Task1-reconstruction robustness features:
    - linear-interpolation ramp / flatline detector (|d2| ~ 0)
    - rolling trimmed/robust range ignoring flatline segments
    - Task2 probability entropy, max confidence, sharp decel/accel peak & burst ratios
    - smoothed 3.75s-scale FHR summary (invariant to high-freq jitter)
    """
    n, T = waves.shape
    rows = []
    names = [
        "t1_flat_d1_frac", "t1_lin_d2_frac", "t1_lin_d2_maxrun",
        "t1_raw_miss", "t1_nonlin_sd", "t1_nonlin_iqr", "t1_nonlin_ad", "t1_nonlin_ptp",
        "t1_sm_sd", "t1_sm_iqr", "t1_sm_ptp", "t1_sm_p95_p05", "t1_sm_t3b3_5s", "t1_sm_t3b3_15s",
        "t1_sm_ad_p95", "t1_sm_ad_max", "t1_sm_tachy155", "t1_sm_tachy160", "t1_sm_brady115",
        "t1_sm_drop10_frac", "t1_sm_drop15_frac", "t1_sm_rise15_frac",
        "t1_jump_gt8", "t1_jump_gt15", "t1_jump_gt25",
        "t1_p2_ent_mean", "t1_p2_ent_std", "t1_p2_conf_mean", "t1_p2_conf_min10",
        "t1_p2_dec_max", "t1_p2_dec_p99", "t1_p2_dec_p95", "t1_p2_dec_p90", "t1_p2_dec_gt05", "t1_p2_dec_gt03",
        "t1_p2_acc_max", "t1_p2_acc_p95", "t1_p2_acc_gt05", "t1_p2_dec_minus_acc",
        "t1_p2_dec_h1_m_h0", "t1_p2_acc_h1_m_h0", "t1_p2_dec_sum_sd",
    ]
    for i in range(n):
        w = np.asarray(waves[i], dtype=np.float32)
        v = np.isfinite(w) & (w >= 50.0) & (w <= 210.0)
        raw_miss = 1.0 - float(v.mean())
        if v.any():
            iv = np.flatnonzero(v)
            f = np.interp(np.arange(T), iv, w[iv]).astype(np.float32)
        else:
            f = np.full(T, 140.0, dtype=np.float32)
        d1 = np.diff(f)
        d2 = np.diff(d1)
        flat = np.abs(d1) < 1e-4
        lin = np.abs(d2) < 1e-3  # catches BOTH flatlines and linear-interpolated dropout ramps!
        flat_frac = float(flat.mean())
        lin_frac = float(lin.mean())
        if lin.any():
            edges = np.flatnonzero(np.diff(np.r_[False, lin, False]))
            lin_maxrun = float((edges[1::2] - edges[::2]).max()) / 4.0
        else:
            lin_maxrun = 0.0
        nl = ~np.r_[lin, False, False]
        fnl = f[nl] if nl.sum() >= 40 else f
        q05, q25, q50, q75, q95 = np.percentile(fnl, [5, 25, 50, 75, 95])
        nl_sd = float(fnl.std())
        nl_iqr = float(q75 - q25)
        nl_ptp = float(fnl.max() - fnl.min())
        d1_nl = np.abs(d1[~np.r_[lin, False]]) if (~np.r_[lin, False]).sum() >= 20 else np.abs(d1)
        nl_ad = float(d1_nl.mean())

        # Smooth at ~4s (16 samples) to remove jitter and inspect macro shape
        sm = f.reshape(T // 16, 16).mean(1)
        sm_q05, sm_q25, sm_q50, sm_q75, sm_q95 = np.percentile(sm, [5, 25, 50, 75, 95])
        sm_sd = float(sm.std())
        sm_iqr = float(sm_q75 - sm_q25)
        sm_ptp = float(sm.max() - sm.min())
        sm_s = np.sort(sm)
        b5 = f.reshape(T // 20, 20).mean(1)
        b5s = np.sort(b5)
        t3b3_5s = float(b5s[-3:].mean() - b5s[:3].mean())
        b15 = f.reshape(T // 60, 60).mean(1)
        b15s = np.sort(b15)
        t3b3_15s = float(b15s[-3:].mean() - b15s[:3].mean())
        sm_ad = np.abs(np.diff(sm))
        sm_res = sm - sm_q50

        p = np.asarray(probs[i], dtype=np.float32)
        p_clip = np.clip(p, 1e-6, 1.0)
        ent = -(p_clip * np.log(p_clip)).sum(axis=0)
        conf = p.max(axis=0)
        acc = p[1]
        dec = p[2]
        mid = T // 2

        rows.append([
            flat_frac, lin_frac, lin_maxrun,
            raw_miss, nl_sd, nl_iqr, nl_ad, nl_ptp,
            sm_sd, sm_iqr, sm_ptp, float(sm_q95 - sm_q05), t3b3_5s, t3b3_15s,
            float(np.percentile(sm_ad, 95)), float(sm_ad.max()),
            float((sm > 155).mean()), float((sm > 160).mean()), float((sm < 115).mean()),
            float((sm_res <= -10).mean()), float((sm_res <= -15).mean()), float((sm_res >= 15).mean()),
            float((np.abs(d1) >= 8).mean()), float((np.abs(d1) >= 15).mean()), float((np.abs(d1) >= 25).mean()),
            float(ent.mean()), float(ent.std()), float(conf.mean()), float(np.percentile(conf, 10)),
            float(dec.max()), float(np.percentile(dec, 99)), float(np.percentile(dec, 95)), float(np.percentile(dec, 90)),
            float((dec >= 0.5).mean()), float((dec >= 0.3).mean()),
            float(acc.max()), float(np.percentile(acc, 95)), float((acc >= 0.5).mean()),
            float(dec.mean() - acc.mean()),
            float(dec[mid:].mean() - dec[:mid].mean()), float(acc[mid:].mean() - acc[:mid].mean()),
            float(dec.reshape(20, 240).mean(1).std()),
        ])
    return names, np.asarray(rows, dtype=np.float32)


def _worker_all(args):
    wave, probs = args
    w = np.asarray(wave, dtype=np.float32)
    p = np.asarray(probs, dtype=np.float32)
    n1, v1 = _extract_one(w, p)
    n2, v2 = _extract_v2(w, p)
    n3, v3 = _extract_v3(w, p)
    return v1, v2, v3, n1, n2, n3


def _worker_vals(args):
    wave, probs = args
    w = np.asarray(wave, dtype=np.float32)
    p = np.asarray(probs, dtype=np.float32)
    _, v1 = _extract_one(w, p)
    _, v2 = _extract_v2(w, p)
    _, v3 = _extract_v3(w, p)
    return np.concatenate([v1, v2, v3]).astype(np.float32)


def extract_matrix(waves: np.ndarray, probs2: np.ndarray, n_jobs: int = 6) -> tuple[list[str], np.ndarray]:
    t0 = time.time()
    n = len(waves)
    # Grab names cleanly from sample 0
    _, _, _, n1, n2, n3 = _worker_all((waves[0], probs2[0]))
    tasks = ((waves[i], probs2[i]) for i in range(n))
    if n_jobs > 1 and n >= 128:
        with mp.Pool(n_jobs) as pool:
            rows = pool.map(_worker_vals, tasks, chunksize=max(8, n // (n_jobs * 8)))
    else:
        rows = [_worker_vals(t) for t in tasks]
    X123 = np.vstack(rows).astype(np.float32)
    nbm, Xbm = extra_block_mu_feats(waves)
    nfa, Xfa = _flow_artifact_feats(waves, probs2)
    names = list(n1) + list(n2) + list(n3) + list(nbm) + list(nfa)
    X = np.nan_to_num(np.hstack([X123, Xbm, Xfa]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  extracted {X.shape} in {time.time()-t0:.1f}s", flush=True)
    return names, X
