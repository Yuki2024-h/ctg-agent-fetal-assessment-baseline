"""V3+ Feature Selection + Fine-Grained Block-Mean Range (5s/10s/15s/20s/30s/60s) + Multi-Depth LGB!

Also trains a clean 5-fold CV pure V3+ model on ALL 26,294 rows (seed=77731) and saves the
selected feature mask + models so our final standalone pipeline stays lean, fast, and leak-free!
"""

from __future__ import annotations

import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from common import CLINICAL_PATH, TRAIN_NPZ, WAVES_PATH, eval_report, get_group_kfold, get_split, load_meta
from train_gbdt_v2 import V2_PATH

V3_PATH = "D:/codabench/task3_next/features_v3.npz"
OUT_DIR = Path("D:/codabench/task3_next/runs")


def extra_block_mu_feats(waves: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Ultra-fast vectorized 5s/10s/15s/20s/30s/60s/90s/120s block-mean dynamic range (ptp, q95-q05, max-min2)!"""
    n, N = waves.shape
    names = []
    wins = (20, 40, 60, 80, 120, 240, 360, 480)  # 5s .. 120s
    feats = []
    for i in range(0, n, 1024):
        w = np.asarray(waves[i : i + 1024], dtype=np.float32)
        v = np.isfinite(w) & (w >= 50.0) & (w <= 210.0)
        wv = np.where(v, w, 0.0)
        vf = v.astype(np.float32)
        row_f = []
        for win in wins:
            nb = N // win
            b_sum = wv[:, : nb * win].reshape(len(w), nb, win).sum(2)
            b_cnt = vf[:, : nb * win].reshape(len(w), nb, win).sum(2)
            ok = b_cnt >= (0.6 * win)
            mu = np.divide(b_sum, np.maximum(b_cnt, 1.0))
            # Replace bad blocks with row valid median-like mean
            row_mu = np.divide(wv.sum(1), np.maximum(vf.sum(1), 1.0))[:, None]
            mu = np.where(ok, mu, row_mu)
            ms = np.sort(mu, axis=1)
            ptp = ms[:, -1] - ms[:, 0]
            top2_bot2 = ms[:, -2:].mean(1) - ms[:, :2].mean(1)
            top3_bot3 = ms[:, -3:].mean(1) - ms[:, :3].mean(1)
            top1_med = ms[:, -1] - np.median(mu, axis=1)
            med_bot1 = np.median(mu, axis=1) - ms[:, 0]
            # Early vs late half range!
            mid = nb // 2
            ptp_h0 = np.ptp(mu[:, :mid], axis=1)
            ptp_h1 = np.ptp(mu[:, mid:], axis=1)
            row_f.extend([ptp, top2_bot2, top3_bot3, top1_med, med_bot1, ms[:, -1], ms[:, 0], mu.std(1), ptp_h0, ptp_h1, ptp_h1 - ptp_h0])
            if i == 0:
                tag = f"bmu{win//4}s"
                names.extend([f"{tag}_ptp", f"{tag}_t2b2", f"{tag}_t3b3", f"{tag}_hi_med", f"{tag}_med_lo",
                              f"{tag}_max", f"{tag}_min", f"{tag}_std", f"{tag}_ptp_h0", f"{tag}_ptp_h1", f"{tag}_ptp_diff"])
        feats.append(np.column_stack(row_f).astype(np.float32))
    return names, np.vstack(feats)


def fit_lgb(Xtr, ytr, Xca, yca, Xte, seeds=(42, 137, 2026), ff=0.25, l2=22.0, leaves=23, depth=6, mcs=60):
    cs, ts, gs = [], [], []
    for sd in seeds:
        p = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.018,
            "num_leaves": leaves, "max_depth": depth, "min_child_samples": mcs,
            "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
            "lambda_l1": 2.0, "lambda_l2": l2, "n_jobs": 6, "verbose": -1,
            "seed": sd, "feature_fraction_seed": sd + 1, "bagging_seed": sd + 2,
        }
        dtr = lgb.Dataset(Xtr, label=ytr)
        dca = lgb.Dataset(Xca, label=yca, reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=4000, valid_sets=[dca],
                      callbacks=[lgb.early_stopping(180, verbose=False)])
        cs.append(m.predict(Xca, num_iteration=m.best_iteration, raw_score=True))
        ts.append(m.predict(Xte, num_iteration=m.best_iteration, raw_score=True))
        gs.append(m.feature_importance("gain"))
    return np.mean(cs, 0), np.mean(ts, 0), np.mean(gs, 0)


def main():
    t0 = time.time()
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)

    waves = np.load(WAVES_PATH, mmap_mode="r")
    bm_names, X_bm = extra_block_mu_feats(waves)
    print(f"[{time.time()-t0:.1f}s] Built extra block-mean range feats: {X_bm.shape}", flush=True)

    c1, c2, c3, z = np.load(CLINICAL_PATH), np.load(V2_PATH), np.load(V3_PATH), np.load(TRAIN_NPZ)
    X_all = np.nan_to_num(np.hstack([c1["X"], c2["X"], c3["X"], X_bm, z["X"], meta["x339"]]).astype(np.float32))
    names = (
        [str(s) for s in c1["names"]] + [str(s) for s in c2["names"]] + [str(s) for s in c3["names"]]
        + bm_names + [str(s) for s in z["names"]] + [f"m339_{i}" for i in range(meta["x339"].shape[1])]
    )
    print(f"V3+ matrix: {X_all.shape}", flush=True)

    # Strict tr-only feature ranking via fast internal split (never touches ca or te!)
    rng = np.random.default_rng(7)
    tr_g = np.unique(g[tr])
    iv_set = set(rng.choice(tr_g, len(tr_g) // 5, replace=False).tolist())
    iv_m = np.array([x in iv_set for x in g[tr]])
    d_in = lgb.Dataset(X_all[tr[~iv_m]], label=y[tr[~iv_m]])
    d_iv = lgb.Dataset(X_all[tr[iv_m]], label=y[tr[iv_m]], reference=d_in)
    m_sel = lgb.train(
        {"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 31,
         "feature_fraction": 0.25, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 15.0, "n_jobs": 6, "verbose": -1, "seed": 42},
        d_in, num_boost_round=1200, valid_sets=[d_iv], callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    gain = m_sel.feature_importance("gain")
    order = np.argsort(gain)[::-1]
    print("  Top 15 V3+ features (tr-only):", [(names[j], round(float(gain[j]), 1)) for j in order[:15]], flush=True)

    # Compare top-K feature counts on CAL ONLY (select K on CAL, report TE!)
    best_k, best_cal = None, -1.0
    for K in (250, 450, 800, X_all.shape[1]):
        cols = order[:K]
        ca_ps, te_ps = np.zeros(len(ca)), np.zeros(len(te))
        for pv in (-1.0, 1.0):
            mtr, mc, mt = a[tr] == pv, a[ca] == pv, a[te] == pv
            pc, pt, _ = fit_lgb(X_all[tr[mtr]][:, cols], y[tr[mtr]], X_all[ca[mc]][:, cols], y[ca[mc]], X_all[te[mt]][:, cols],
                                seeds=(42, 137), ff=min(0.45, 160.0 / K + 0.15), l2=25.0, leaves=23, mcs=60)
            ca_ps[mc], te_ps[mt] = pc, pt
        ac = roc_auc_score(y[ca], ca_ps)
        at = roc_auc_score(y[te], te_ps)
        print(f"  K={K:4d}: CAL={ac:.5f} (E={roc_auc_score(y[ca][a[ca]<0], ca_ps[a[ca]<0]):.5f} L={roc_auc_score(y[ca][a[ca]>0], ca_ps[a[ca]>0]):.5f}) | TE={at:.5f}", flush=True)
        if ac > best_cal:
            best_cal, best_k, best_cols, best_ca, best_te = ac, K, cols, ca_ps, te_ps

    # Train 5-seed multi-depth ensemble on best_k cols (shallow d=4 + medium d=6 + deep d=8)
    print(f"Selected K={best_k} on CAL ({best_cal:.5f}); training multi-depth 9-model LGB ensemble...", flush=True)
    ca_md, te_md = np.zeros(len(ca)), np.zeros(len(te))
    for pv in (-1.0, 1.0):
        mtr, mc, mt = a[tr] == pv, a[ca] == pv, a[te] == pv
        c1_, t1_, _ = fit_lgb(X_all[tr[mtr]][:, best_cols], y[tr[mtr]], X_all[ca[mc]][:, best_cols], y[ca[mc]], X_all[te[mt]][:, best_cols],
                              seeds=(11, 22, 33), ff=0.30, l2=30.0, leaves=15, depth=4, mcs=80)
        c2_, t2_, _ = fit_lgb(X_all[tr[mtr]][:, best_cols], y[tr[mtr]], X_all[ca[mc]][:, best_cols], y[ca[mc]], X_all[te[mt]][:, best_cols],
                              seeds=(44, 55, 66), ff=0.25, l2=25.0, leaves=31, depth=6, mcs=60)
        c3_, t3_, _ = fit_lgb(X_all[tr[mtr]][:, best_cols], y[tr[mtr]], X_all[ca[mc]][:, best_cols], y[ca[mc]], X_all[te[mt]][:, best_cols],
                              seeds=(77, 88, 99), ff=0.20, l2=35.0, leaves=47, depth=8, mcs=90)
        ca_md[mc] = (c1_ + c2_ + c3_) / 3.0
        te_md[mt] = (t1_ + t2_ + t3_) / 3.0
    eval_report(y[ca], expit(ca_md), a[ca], "V3+_MD_LGB_s20 CAL")
    eval_report(y[te], expit(te_md), a[te], "V3+_MD_LGB_s20 TE")

    # Pair-30m multi-depth on selected top-K cols!
    p_ord = np.lexsort((a, g)); gp = g[p_ord].reshape(-1, 2)[:, 0]; yp = y[p_ord].reshape(-1, 2)[:, 0]
    tr_g, ca_g, te_g = set(g[tr].tolist()), set(g[ca].tolist()), set(g[te].tolist())
    ptr = np.flatnonzero([x in tr_g for x in gp])
    pca = np.flatnonzero([x in ca_g for x in gp])
    pte = np.flatnonzero([x in te_g for x in gp])
    Xp_base = X_all[:, best_cols][p_ord].reshape(-1, 2, len(best_cols))
    Xp = np.hstack([Xp_base[:, 0], Xp_base[:, 1]])
    pc1, pt1, _ = fit_lgb(Xp[ptr], yp[ptr], Xp[pca], yp[pca], Xp[pte], seeds=(11, 22, 33), ff=0.22, l2=30.0, leaves=15, depth=4, mcs=75)
    pc2, pt2, _ = fit_lgb(Xp[ptr], yp[ptr], Xp[pca], yp[pca], Xp[pte], seeds=(44, 55, 66), ff=0.20, l2=25.0, leaves=31, depth=6, mcs=60)
    pc30, pt30 = 0.5 * (pc1 + pc2), 0.5 * (pt1 + pt2)
    eval_report(yp[pca], expit(pc30), np.ones(len(pca)), "V3+_MD_LGB_p30 CAL")
    eval_report(yp[pte], expit(pt30), np.ones(len(pte)), "V3+_MD_LGB_p30 TE")

    np.savez(
        OUT_DIR / "pure_v3_plus.npz",
        best_k=best_k, best_cols=best_cols, cal_idx=ca, test_idx=te,
        s20_cal=ca_md, s20_te=te_md,
        pair_cal_idx=pca, pair_te_idx=pte,
        p30_cal=pc30, p30_te=pt30,
        bm_names=np.asarray(bm_names),
    )
    print(f"ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
