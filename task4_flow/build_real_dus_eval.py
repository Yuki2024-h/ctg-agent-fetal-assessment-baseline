"""Run exact official Task1Tool -> Task2Tool -> Task3Tool on all locally pulled Task 4 .wav files!

Measures:
1. Exact Task1Tool error physics vs ground-truth .fetal (from domain.npz):
   missing_rate, coverage (>=0.95 abstain rate), MAE, RMSE, bias, |err|>10/20/40 bpm,
   autocorrelation, lag-1/lag-4 |diff|, zero-d2 (linear-fill) fraction, y=0 vs y=1 stats!
2. Real end-to-end Flow baseline scores (off_flow, off_native, and zero-shot t3_inc/pat/spec).
3. Saves D:/codabench/task4_flow/cache/real_dus_eval.npz for exact zero-sim validation!
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
from common import compute_metrics  # noqa: E402
from ctg_baseline.config import CHECKPOINTS, TASK1_MIN_COVERAGE  # noqa: E402
from ctg_baseline.tools import Task1Tool, Task2Tool, Task3Tool, fill_fhr  # noqa: E402
from models_dl import build_model  # noqa: E402
from train_dl import GpuChannelizer  # noqa: E402

OUT_DIR = Path(r"D:\codabench\task4_flow\cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(r"D:\codabench\official\data")


def main():
    t0 = time.time()
    with (DATA_ROOT / "task4/manifests/train.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    dom = np.load(r"D:\codabench\team\runs\task3\chase\domain.npz")
    dom_x, dom_y = dom["x"], dom["y"].astype(np.int64)

    real_idx = []
    for i, r in enumerate(rows):
        wp = DATA_ROOT / r["wav_path"]
        if wp.is_file() and wp.stat().st_size > 10000:
            real_idx.append(i)
    print(f"Found {len(real_idx)} real Task 4 .wav files (out of {len(rows)})", flush=True)
    if not real_idx:
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t1 = Task1Tool(dev)
    t2 = Task2Tool(dev)
    t3n = Task3Tool(dev, CHECKPOINTS["task3_native"])
    t3f = Task3Tool(dev, CHECKPOINTS["task3_flow"])

    # Also load zero-shot Task 3 DL models
    ch = GpuChannelizer().to(dev)
    t3_models = {}
    for tag, arch in [("inc", "fast_inception"), ("pat", "patch_mlp_gru"), ("spec", "spec2d")]:
        ck = torch.load(rf"D:\codabench\task3_next\runs\s20_{arch}_kd.pt", map_location=dev, weights_only=False)
        m = build_model(arch, in_ch=18, tab_dim=ck.get("tab_dim", 0)).to(dev)
        m.load_state_dict(ck["state"])
        m.eval()
        t3_models[tag] = m

    N = len(real_idx)
    t1_fhr = np.empty((N, 4800), dtype=np.float32)
    ref_fhr = np.empty((N, 4800), dtype=np.float32)
    miss_t1 = np.empty(N, dtype=np.float32)
    probs2 = np.empty((N, 3, 4800), dtype=np.float32)
    pn = np.empty(N, dtype=np.float32)
    pf = np.empty(N, dtype=np.float32)
    p_inc = np.empty(N, dtype=np.float32)
    p_pat = np.empty(N, dtype=np.float32)
    p_spec = np.empty(N, dtype=np.float32)
    ys = np.empty(N, dtype=np.int64)
    rec_ids = []

    for k, i in enumerate(real_idx):
        r = rows[i]
        rec_ids.append(r["record_id"])
        ys[k] = dom_y[i]
        ref_fhr[k] = dom_x[i]
        res1 = t1.run(DATA_ROOT / r["wav_path"], batch_size=64)
        fhr1 = res1["fhr"].astype(np.float32)
        t1_fhr[k] = fhr1
        miss_t1[k] = float(res1["missing_rate"])
        res2 = t2.run(fhr1)
        p2 = res2["probabilities"].astype(np.float32)
        probs2[k] = p2
        pn[k] = float(t3n.run(fhr1, p2)["risk_probability"])
        pf[k] = float(t3f.run(fhr1, p2)["risk_probability"])
        with torch.no_grad():
            wt = torch.from_numpy(fhr1[None]).to(dev)
            vt = torch.ones_like(wt, dtype=torch.bool)
            zt = torch.zeros_like(wt, dtype=torch.bool)
            pt = torch.from_numpy(p2[None]).to(dev)
            feats = ch(wt, vt, zt, pt, training=False)
            p_inc[k] = float(torch.sigmoid(t3_models["inc"](feats)).item())
            p_pat[k] = float(torch.sigmoid(t3_models["pat"](feats)).item())
            p_spec[k] = float(torch.sigmoid(t3_models["spec"](feats)).item())
        if (k + 1) % 20 == 0 or k + 1 == N:
            print(f"  [{k+1}/{N}] elapsed={time.time()-t0:.1f}s last_miss={miss_t1[k]:.4f}", flush=True)

    # Save exact cache
    np.savez_compressed(
        OUT_DIR / "real_dus_eval.npz",
        real_idx=np.asarray(real_idx, dtype=np.int64),
        record_ids=np.asarray(rec_ids),
        y=ys,
        t1_fhr=t1_fhr,
        ref_fhr=ref_fhr,
        miss_t1=miss_t1,
        probs2=probs2.astype(np.float16),
        pn=pn,
        pf=pf,
        p_inc=p_inc,
        p_pat=p_pat,
        p_spec=p_spec,
    )

    # Physics summary
    maes, rmses, biases, g10, g20, g40, lin_f, ad1, ad4, ref_ad1, ref_sd, t1_sd = [], [], [], [], [], [], [], [], [], [], [], []
    err_ac1 = []
    for k in range(N):
        ok = np.isfinite(ref_fhr[k]) & (ref_fhr[k] >= 50) & (ref_fhr[k] <= 210)
        e = t1_fhr[k, ok] - ref_fhr[k, ok]
        maes.append(np.mean(np.abs(e)))
        rmses.append(np.sqrt(np.mean(e * e)))
        biases.append(np.mean(e))
        g10.append(np.mean(np.abs(e) > 10))
        g20.append(np.mean(np.abs(e) > 20))
        g40.append(np.mean(np.abs(e) > 40))
        if len(e) > 10:
            err_ac1.append(np.corrcoef(e[:-1], e[1:])[0, 1])
        d1 = np.diff(t1_fhr[k])
        d2 = np.diff(d1)
        lin_f.append(np.mean(np.abs(d2) < 1e-3))
        ad1.append(np.mean(np.abs(d1)))
        ad4.append(np.mean(np.abs(t1_fhr[k, 4:] - t1_fhr[k, :-4])))
        rf = fill_fhr(ref_fhr[k])[0]
        ref_ad1.append(np.mean(np.abs(np.diff(rf))))
        ref_sd.append(np.std(rf))
        t1_sd.append(np.std(t1_fhr[k]))

    print("\n=== REAL Task1Tool Error Physics ===", flush=True)
    print(f"  N={N}  pos={int(ys.sum())} ({ys.mean():.3f})  abstain(cov<0.95)={(miss_t1 > (1-TASK1_MIN_COVERAGE)).mean():.3f}")
    print(f"  miss_t1 q=[0,.5,.75,.9,.95,1]: {np.quantile(miss_t1, [0,.5,.75,.9,.95,1]).round(4)}")
    print(f"  miss_t1 y0={miss_t1[ys==0].mean():.4f}  y1={miss_t1[ys==1].mean():.4f}")
    print(f"  MAE mean/med/p90: {np.mean(maes):.2f} / {np.median(maes):.2f} / {np.quantile(maes,0.9):.2f} bpm")
    print(f"  RMSE mean/med/p90: {np.mean(rmses):.2f} / {np.median(rmses):.2f} / {np.quantile(rmses,0.9):.2f} bpm")
    print(f"  bias mean/std: {np.mean(biases):.2f} +/- {np.std(biases):.2f} bpm")
    print(f"  |err|>10/20/40 bpm: {np.mean(g10):.4f} / {np.mean(g20):.4f} / {np.mean(g40):.4f}  err_ac1={np.nanmean(err_ac1):.4f}")
    print(f"  t1 linear-d2 frac mean/med/p90: {np.mean(lin_f):.4f} / {np.median(lin_f):.4f} / {np.quantile(lin_f,0.9):.4f}")
    print(f"  t1 ad1={np.mean(ad1):.3f} ad4={np.mean(ad4):.3f} | ref ad1={np.mean(ref_ad1):.3f}")
    print(f"  t1 sd={np.mean(t1_sd):.2f} (y0={np.mean(np.array(t1_sd)[ys==0]):.2f}, y1={np.mean(np.array(t1_sd)[ys==1]):.2f}) | ref sd={np.mean(ref_sd):.2f}")
    print(f"  T2 acc/dec on real t1_fhr: y0=({probs2[ys==0,1].mean():.4f},{probs2[ys==0,2].mean():.4f}) y1=({probs2[ys==1,1].mean():.4f},{probs2[ys==1,2].mean():.4f})")
    print(f"  corr(off_nat, off_flow)={np.corrcoef(pn, pf)[0,1]:.4f}")

    if ys.sum() > 0 and (1 - ys).sum() > 0:
        print("\n=== REAL DUS -> Task1 -> Task2 -> Task3 Scores ===")
        avg3 = (p_inc + p_pat + p_spec) / 3.0
        for nm, pr in [("off_native", pn), ("off_flow", pf), ("t3_inc_0s", p_inc), ("t3_pat_0s", p_pat), ("t3_spec_0s", p_spec), ("t3_avg3_0s", avg3)]:
            r = compute_metrics(ys, pr, 0.5)
            print(f"  {nm:12s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1={r['f1']:.5f} nMCC={r['nmcc']:.5f} Brier={r['brier']:.5f}")


if __name__ == "__main__":
    main()
