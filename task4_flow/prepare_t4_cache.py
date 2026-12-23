"""Build compact Task 4 evaluation cache across clean + 5 simulated Task 1 regimes (+ Task 2 probs & official baselines).

Runs Task2Tool (task2_light_unet.pt), official task3_fused_native.pt, and official task3_fused_flow.pt
on ALL 3,016 real Task 4 waveforms (domain.npz) across all regimes, strictly saving under cache/t4_regimes/.
Also extracts phase-free V1+V2+V3+BlockMu+FlowArtifact features for GBDT/TabResNet training & eval!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")

from common import compute_metrics  # noqa: E402
from ctg_baseline.config import CHECKPOINTS  # noqa: E402
from ctg_baseline.tools import Task2Tool, Task3Tool  # noqa: E402
from extract_t4_features import extract_matrix  # noqa: E402
from sim_task1 import simulate_regime  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_t2_official(waves: np.ndarray, dev: torch.device, t2, t3n, t3f):
    N = len(waves)
    probs2 = np.empty((N, 3, 4800), dtype=np.float16)
    pn = np.empty(N, dtype=np.float32)
    pf = np.empty(N, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, 64):
            w = waves[i : i + 64].astype(np.float32)
            inp2 = torch.from_numpy(np.clip((w - 110.0) / 50.0, -1.2, 2.0)[:, None]).to(dev)
            p2 = t2(inp2)
            ws = torch.from_numpy(((w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8))[:, None]).to(dev)
            probs2[i : i + 64] = p2.cpu().numpy().astype(np.float16)
            pn[i : i + 64] = t3n(ws, p2).squeeze(-1).cpu().numpy()
            pf[i : i + 64] = t3f(ws, p2).squeeze(-1).cpu().numpy()
    return probs2, pn, pf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="+", default=["clean", "t1_mild", "t1_hard", "t1_extreme", "t1_glitch", "t1_wide_smooth"])
    ap.add_argument("--skip-feats", action="store_true")
    ap.add_argument("--only-feats", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=6)
    args = ap.parse_args()

    dom = np.load(r"D:\codabench\team\runs\task3\chase\domain.npz")
    x4_raw, y4 = dom["x"], dom["y"].astype(np.int64)

    if not args.only_feats:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t2 = Task2Tool(dev).model
        t3n = Task3Tool(dev, CHECKPOINTS["task3_native"]).model
        t3f = Task3Tool(dev, CHECKPOINTS["task3_flow"]).model

        for idx_r, reg in enumerate(args.regimes):
            out_p = CACHE_DIR / f"{reg}.npz"
            if out_p.exists():
                print(f"[SKIP] {out_p} already exists", flush=True)
                continue
            t0 = time.time()
            w_sim, miss = simulate_regime(x4_raw, reg, seed=1000 + idx_r * 37)
            p2, pn, pf = run_t2_official(w_sim, dev, t2, t3n, t3f)
            np.savez_compressed(
                out_p,
                waves=w_sim.astype(np.float16),
                miss=miss.astype(np.float32),
                probs2=p2,
                pn=pn,
                pf=pf,
                y=y4,
            )
            rn = compute_metrics(y4, pn, 0.5)
            rf = compute_metrics(y4, pf, 0.5)
            print(
                f"[{reg:14s}] {time.time()-t0:5.1f}s miss={miss.mean():.4f} | "
                f"off_nat AUC={rn['auroc']:.5f} F1={rn['f1']:.5f} | "
                f"off_flow AUC={rf['auroc']:.5f} F1={rf['f1']:.5f} nMCC={rf['nmcc']:.5f} Brier={rf['brier']:.5f}",
                flush=True,
            )

    if not args.skip_feats:
        for reg in args.regimes:
            in_p = CACHE_DIR / f"{reg}.npz"
            fp = CACHE_DIR / f"{reg}_feats.npz"
            if not in_p.exists() or fp.exists():
                continue
            print(f"Extracting phase-free features for {reg}...", flush=True)
            d = np.load(in_p)
            names, X = extract_matrix(d["waves"].astype(np.float32), d["probs2"].astype(np.float32), n_jobs=args.n_jobs)
            np.savez_compressed(fp, X=X.astype(np.float32), names=np.asarray(names), y=y4)


if __name__ == "__main__":
    main()
