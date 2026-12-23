"""Build 3 independent physics-calibrated t1_phys_v2 draws across all 3,016 Task 4 rows (+ Task 2 + features).

Also generates a compact Task 4 evaluation table including `t1_phys_v2` so all neural and tabular models
train & evaluate on the EXACT measured nonlinear Task1Tool transfer curve (<118 bpm collapse -> ~145+/-15).
"""

from __future__ import annotations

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


def main():
    dom = np.load(r"D:\codabench\team\runs\task3\chase\domain.npz")
    x4_raw, y4 = dom["x"], dom["y"].astype(np.int64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t2 = Task2Tool(dev).model
    t3n = Task3Tool(dev, CHECKPOINTS["task3_native"]).model
    t3f = Task3Tool(dev, CHECKPOINTS["task3_flow"]).model

    for name, seed in [("t1_phys_v2", 2027), ("t1_phys_v2_b", 4054), ("t1_phys_v2_c", 6081)]:
        out_p = CACHE_DIR / f"{name}.npz"
        fp = CACHE_DIR / f"{name}_feats.npz"
        if not out_p.exists():
            t0 = time.time()
            w_sim, miss = simulate_regime(x4_raw, "t1_phys_v2", seed=seed)
            N = len(w_sim)
            p2 = np.empty((N, 3, 4800), dtype=np.float16)
            pn = np.empty(N, dtype=np.float32)
            pf = np.empty(N, dtype=np.float32)
            with torch.no_grad():
                for i in range(0, N, 64):
                    w = w_sim[i : i + 64]
                    inp2 = torch.from_numpy(np.clip((w - 110.0) / 50.0, -1.2, 2.0)[:, None]).to(dev)
                    pr2 = t2(inp2)
                    ws = torch.from_numpy(((w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8))[:, None]).to(dev)
                    p2[i : i + 64] = pr2.cpu().numpy().astype(np.float16)
                    pn[i : i + 64] = t3n(ws, pr2).squeeze(-1).cpu().numpy()
                    pf[i : i + 64] = t3f(ws, pr2).squeeze(-1).cpu().numpy()
            np.savez_compressed(out_p, waves=w_sim.astype(np.float16), miss=miss, probs2=p2, pn=pn, pf=pf, y=y4)
            rn = compute_metrics(y4, pn, 0.5)
            rf = compute_metrics(y4, pf, 0.5)
            print(f"[{name}] {time.time()-t0:.1f}s | off_nat={rn['auroc']:.5f} | off_flow={rf['auroc']:.5f} F1={rf['f1']:.5f} nMCC={rf['nmcc']:.5f} Brier={rf['brier']:.5f}", flush=True)
        if not fp.exists():
            d = np.load(out_p)
            names, X = extract_matrix(d["waves"].astype(np.float32), d["probs2"].astype(np.float32), n_jobs=5)
            np.savez_compressed(fp, X=X.astype(np.float32), names=np.asarray(names), y=y4)


if __name__ == "__main__":
    main()
