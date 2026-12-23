"""Quick ablation testing V3 Volatility-of-Volatility / Micro-Burst features on top of V1+V2!"""

from __future__ import annotations

import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from common import CLINICAL_PATH, TRAIN_NPZ, eval_report, get_split, load_meta
from train_gbdt_v2 import V2_PATH

V3_PATH = "D:/codabench/task3_next/features_v3.npz"
OUT_DIR = Path("D:/codabench/task3_next/runs")


def fit_lgb(Xtr, ytr, Xca, yca, Xte, seeds=(42, 137, 2026), ff=0.20, l2=22.0, leaves=23, mcs=55):
    cs, ts, gs = [], [], []
    for sd in seeds:
        p = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.02,
            "num_leaves": leaves, "max_depth": 6, "min_child_samples": mcs,
            "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
            "lambda_l1": 2.0, "lambda_l2": l2, "n_jobs": 6, "verbose": -1,
            "seed": sd, "feature_fraction_seed": sd + 1, "bagging_seed": sd + 2,
        }
        dtr = lgb.Dataset(Xtr, label=ytr)
        dca = lgb.Dataset(Xca, label=yca, reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=3500, valid_sets=[dca],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        cs.append(m.predict(Xca, num_iteration=m.best_iteration, raw_score=True))
        ts.append(m.predict(Xte, num_iteration=m.best_iteration, raw_score=True))
        gs.append(m.feature_importance("gain"))
    return np.mean(cs, 0), np.mean(ts, 0), np.mean(gs, 0)


def main():
    t0 = time.time()
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)
    c1, c2, c3, z = np.load(CLINICAL_PATH), np.load(V2_PATH), np.load(V3_PATH), np.load(TRAIN_NPZ)
    X = np.nan_to_num(np.hstack([c1["X"], c2["X"], c3["X"], z["X"], meta["x339"]]).astype(np.float32))
    names = [str(s) for s in c1["names"]] + [str(s) for s in c2["names"]] + [str(s) for s in c3["names"]] + [str(s) for s in z["names"]] + [f"m339_{i}" for i in range(meta["x339"].shape[1])]
    print(f"V3 pure matrix: {X.shape} (v3={c3['X'].shape[1]})", flush=True)

    # Phase-split pure V3
    ca_ps, te_ps = np.zeros(len(ca)), np.zeros(len(te))
    g_tot = np.zeros(X.shape[1])
    for pv, nm in ((-1.0, "EARLY"), (1.0, "LATE")):
        mtr, mc, mt = a[tr] == pv, a[ca] == pv, a[te] == pv
        pc, pt, gn = fit_lgb(X[tr[mtr]], y[tr[mtr]], X[ca[mc]], y[ca[mc]], X[te[mt]])
        ca_ps[mc], te_ps[mt] = pc, pt
        g_tot += gn
        print(f"  v3_phase {nm}: CAL={roc_auc_score(y[ca[mc]], pc):.5f} TE={roc_auc_score(y[te[mt]], pt):.5f}", flush=True)
    eval_report(y[ca], expit(ca_ps), a[ca], "pure_lgb_v3_phase CAL")
    eval_report(y[te], expit(te_ps), a[te], "pure_lgb_v3_phase TE")
    v3_set = set(str(s) for s in c3["names"])
    top_v3 = [(g_tot[j], names[j]) for j in range(len(names)) if names[j] in v3_set]
    print("  Top 10 V3 vol-of-vol features:", [(nm, round(val, 1)) for val, nm in sorted(top_v3, reverse=True)[:10]], flush=True)

    # Also test pure 30-min pair V3!
    p_ord = np.lexsort((a, g)); gp = g[p_ord].reshape(-1, 2)[:, 0]; yp = y[p_ord].reshape(-1, 2)[:, 0]
    tr_g, ca_g, te_g = set(g[tr].tolist()), set(g[ca].tolist()), set(g[te].tolist())
    ptr = np.flatnonzero([x in tr_g for x in gp])
    pca = np.flatnonzero([x in ca_g for x in gp])
    pte = np.flatnonzero([x in te_g for x in gp])
    Xp = X[p_ord].reshape(-1, 2, X.shape[1])
    Xp = np.hstack([Xp[:, 0], Xp[:, 1]])
    pc30, pt30, _ = fit_lgb(Xp[ptr], yp[ptr], Xp[pca], yp[pca], Xp[pte], ff=0.18, l2=25.0, leaves=31, mcs=65)
    eval_report(yp[pca], expit(pc30), np.ones(len(pca)), "pure_lgb_v3_p30 CAL")
    eval_report(yp[pte], expit(pt30), np.ones(len(pte)), "pure_lgb_v3_p30 TE")

    np.savez(OUT_DIR / "pure_v3.npz", cal_idx=ca, test_idx=te, v3_s20_cal=ca_ps, v3_s20_te=te_ps,
             pair_cal_idx=pca, pair_te_idx=pte, v3_p30_cal=pc30, v3_p30_te=pt30)
    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
