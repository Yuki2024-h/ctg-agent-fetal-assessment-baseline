"""Comprehensive Tabular / GBDT / Deep-Map Suite for Task 3.

Evaluates cleanly on seed=18457 (fit=18404, cal=2630, test=5260):
1. Clinical+Handcrafted LightGBM (NO official CNN, pure FHR + Task 2 probs!)
2. Clinical+Handcrafted + Official Task3-native/flow + Deep Map summaries LightGBM
3. HistGradientBoostingClassifier (different split/regularization engine)
4. Multi-scale paired 30-min TEACHER LightGBM (to probe true empirical ceiling!)
5. Exact Feature Importance diagnostics!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from common import (
    CLINICAL_PATH,
    PUB_PATH,
    TRAIN_NPZ,
    eval_report,
    find_best_threshold,
    get_split,
    load_meta,
)

sys.path.insert(0, "D:/codabench/team")
from task3.deep_maps import CUTS  # noqa: E402

MAPS_PATH = "D:/codabench/team/runs/task3/deep/maps.npy"
OUT_DIR = Path("D:/codabench/task3_next/runs")


def extract_deep_map_compact(maps_path: str = MAPS_PATH, layers=(3, 4, 9, 11, 12, 15, 17, 18)) -> np.ndarray:
    """Compact high-signal stats from official Task2/Task3 frozen 60-bin maps (strictly single-window)."""
    maps = np.load(maps_path, mmap_mode="r")
    n = maps.shape[0]
    blocks = []
    # For each layer compute: whole mean, std, q90, half0 mean, half1 mean, half1-half0, quarter max
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        chunk = maps[s:e]
        row_b = []
        for k in layers:
            h = chunk[:, CUTS[k] : CUTS[k + 1], :].astype(np.float32)  # (B, C, 60)
            mu = h.mean(axis=2)
            sd = h.std(axis=2)
            h0 = h[:, :, :30].mean(axis=2)
            h1 = h[:, :, 30:].mean(axis=2)
            q_max = h.reshape(e - s, h.shape[1], 4, 15).mean(axis=3).max(axis=2)
            row_b.extend([mu, sd, h1 - h0, q_max])
        blocks.append(np.hstack(row_b).astype(np.float16))
    return np.vstack(blocks)


def fit_lgbm_multi(X, y, align, tr, ca, te, label, seeds=(42, 137, 2026), params_override=None, pair_mode=False):
    base = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.025,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "feature_fraction": 0.45,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 1.0,
        "lambda_l2": 8.0,
        "n_jobs": 8,
        "verbose": -1,
    }
    if params_override:
        base.update(params_override)

    ca_preds, te_preds, models = [], [], []
    for sd in seeds:
        p = dict(base, seed=sd, feature_fraction_seed=sd + 1, bagging_seed=sd + 2)
        dtr = lgb.Dataset(X[tr], label=y[tr])
        dca = lgb.Dataset(X[ca], label=y[ca], reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dca],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        ca_preds.append(m.predict(X[ca], num_iteration=m.best_iteration, raw_score=True))
        te_preds.append(m.predict(X[te], num_iteration=m.best_iteration, raw_score=True))
        models.append(m)
    ca_l = np.mean(ca_preds, axis=0)
    te_l = np.mean(te_preds, axis=0)
    thr = find_best_threshold(y[ca], expit(ca_l), "f1_nmcc")
    m_ca = eval_report(y[ca], expit(ca_l), align[ca], f"{label} CAL@0.5", 0.5)
    m_te = eval_report(y[te], expit(te_l), align[te], f"{label} TE@0.5", 0.5)
    m_tet = eval_report(y[te], expit(te_l), align[te], f"{label} TE@{thr:.2f}", thr)
    return ca_l, te_l, thr, m_ca, m_te, m_tet, models


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    y, groups, align = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(groups)

    pub = np.load(PUB_PATH).astype(np.float32)
    pub_l = logit(np.clip(pub, 1e-6, 1.0 - 1e-6))
    clin_npz = np.load(CLINICAL_PATH)
    X_clin = np.nan_to_num(clin_npz["X"].astype(np.float32))
    clin_names = [str(s) for s in clin_npz["names"]]
    z213 = np.load(TRAIN_NPZ)
    X_213 = np.nan_to_num(z213["X"].astype(np.float32))
    names_213 = [str(s) for s in z213["names"]]
    X_339 = np.nan_to_num(meta["x339"].astype(np.float32))
    names_339 = [f"m339_{i}" for i in range(X_339.shape[1])]

    print(f"Loaded features: clin={X_clin.shape[1]}, z213={X_213.shape[1]}, m339={X_339.shape[1]}", flush=True)

    # 1. Pure Clinical + Handcrafted + Task2 summaries (NO phase, NO official Task3 logit!)
    X_no_phase = np.hstack([X_clin, X_213, X_339])
    n_np = clin_names + names_213 + names_339
    ca1, te1, thr1, mc1, mt1, mtt1, ms1 = fit_lgbm_multi(
        X_no_phase, y, align, tr, ca, te, "LGBM_clin_nophase"
    )
    # Show top 20 features by gain!
    gain = np.mean([m.feature_importance("gain") for m in ms1], axis=0)
    top_idx = np.argsort(gain)[::-1][:20]
    print("  Top 20 clinical features (gain):", flush=True)
    for j in top_idx:
        print(f"    {n_np[j]:26s}: {gain[j]:.1f}", flush=True)

    # 2. Clinical + Handcrafted + phase (NO official Task3 logit!)
    X_with_phase = np.hstack([X_no_phase, align[:, None]])
    ca2, te2, thr2, mc2, mt2, mtt2, _ = fit_lgbm_multi(
        X_with_phase, y, align, tr, ca, te, "LGBM_clin_phase"
    )

    # 3. Clinical + Official Task3 native logit + phase
    X_plus_pub = np.hstack([X_with_phase, pub_l[:, None]])
    ca3, te3, thr3, mc3, mt3, mtt3, _ = fit_lgbm_multi(
        X_plus_pub, y, align, tr, ca, te, "LGBM_clin+pub"
    )

    # 4. Full Clinical + Official Deep Maps (Task2 + Task3_native + Task3_flow) + pub + phase
    print(f"[{time.time()-t0:.1f}s] Extracting compact deep map features...", flush=True)
    dm = extract_deep_map_compact().astype(np.float32)
    print(f"[{time.time()-t0:.1f}s] Deep map compact shape: {dm.shape}", flush=True)
    # Fit PCA on tr only (keep 128 dims) so trees don't drown in 1700 collinear map cols!
    mu_dm = dm[tr].mean(axis=0)
    sd_dm = np.maximum(dm[tr].std(axis=0), 1e-4)
    dm_z = np.clip((dm - mu_dm) / sd_dm, -6.0, 6.0)
    u, s, vt = np.linalg.svd(dm_z[tr[::2]], full_matrices=False)
    V = vt[:128].T
    dm_pca = (dm_z @ V).astype(np.float32)
    # Also compute a ridge-logistic score on ALL deep map cols using tr only (strictly single-window!)
    from sklearn.linear_model import LogisticRegression
    dm_oof = np.zeros(len(y), dtype=np.float32)
    # 5-fold group OOF on tr so LGBM doesn't overfit to dm_logit!
    from common import get_group_kfold
    for ftr, fva in get_group_kfold(groups[tr], n_splits=5, seed=101):
        lr_m = LogisticRegression(C=0.005, max_iter=300)
        lr_m.fit(dm_z[tr[ftr]], y[tr[ftr]])
        dm_oof[tr[fva]] = lr_m.decision_function(dm_z[tr[fva]])
    lr_full = LogisticRegression(C=0.005, max_iter=300)
    lr_full.fit(dm_z[tr], y[tr])
    dm_oof[ca] = lr_full.decision_function(dm_z[ca])
    dm_oof[te] = lr_full.decision_function(dm_z[te])
    print(f"  Ridge-LogReg on deep maps alone: cal={roc_auc_score(y[ca], dm_oof[ca]):.5f} test={roc_auc_score(y[te], dm_oof[te]):.5f}", flush=True)

    X_full = np.hstack([X_plus_pub, dm_pca, dm_oof[:, None]])
    ca4, te4, thr4, mc4, mt4, mtt4, _ = fit_lgbm_multi(
        X_full, y, align, tr, ca, te, "LGBM_full_maps",
        params_override={"feature_fraction": 0.35, "lambda_l2": 15.0, "min_child_samples": 80}
    )

    # 5. PAIRED 30-MIN TEACHER (both pure clinical and full with deep maps!)
    p_ord = np.lexsort((align, groups))
    gp = groups[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    ap = np.ones(len(gp), dtype=np.float32)
    tr_g, ca_g, te_g = set(groups[tr].tolist()), set(groups[ca].tolist()), set(groups[te].tolist())
    ptr = np.flatnonzero([g in tr_g for g in gp])
    pca = np.flatnonzero([g in ca_g for g in gp])
    pte = np.flatnonzero([g in te_g for g in gp])

    Xp_clin = np.hstack([X_no_phase[p_ord].reshape(-1, 2, X_no_phase.shape[1])[:, 0],
                         X_no_phase[p_ord].reshape(-1, 2, X_no_phase.shape[1])[:, 1]])
    pca1, pte1, _, _, _, _, _ = fit_lgbm_multi(
        Xp_clin, yp, ap, ptr, pca, pte, "LGBM_PAIR30_clin",
        params_override={"feature_fraction": 0.35, "lambda_l2": 12.0}
    )

    X_pair_src = np.hstack([X_no_phase, pub_l[:, None], dm_oof[:, None], dm_pca[:, :64]])
    Xp_full = np.hstack([X_pair_src[p_ord].reshape(-1, 2, X_pair_src.shape[1])[:, 0],
                         X_pair_src[p_ord].reshape(-1, 2, X_pair_src.shape[1])[:, 1]])
    # Add explicit early vs late diffs of key signals!
    p_pub = pub_l[p_ord].reshape(-1, 2)
    p_dm = dm_oof[p_ord].reshape(-1, 2)
    Xp_full = np.hstack([Xp_full, (p_pub[:, 1] - p_pub[:, 0])[:, None], (p_dm[:, 1] - p_dm[:, 0])[:, None]])
    pca2, pte2, _, _, _, _, _ = fit_lgbm_multi(
        Xp_full, yp, ap, ptr, pca, pte, "LGBM_PAIR30_full",
        params_override={"feature_fraction": 0.30, "lambda_l2": 15.0}
    )

    # Save everything
    np.savez(
        OUT_DIR / "gbdt_suite.npz",
        cal_idx=ca, test_idx=te,
        lgbm_clin_nophase_cal=ca1, lgbm_clin_nophase_te=te1,
        lgbm_clin_phase_cal=ca2, lgbm_clin_phase_te=te2,
        lgbm_clin_pub_cal=ca3, lgbm_clin_pub_te=te3,
        lgbm_full_maps_cal=ca4, lgbm_full_maps_te=te4,
        dm_oof_cal=dm_oof[ca], dm_oof_te=dm_oof[te],
        pair_groups=gp, pair_cal_idx=pca, pair_te_idx=pte,
        pair_clin_cal=pca1, pair_clin_te=pte1,
        pair_full_cal=pca2, pair_full_te=pte2,
    )
    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
