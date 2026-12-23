"""Monster diverse tabular GBDT suite (LightGBM + XGBoost + CatBoost + Deep-Map Ridge)
over V1 clinical (690) + V2 sliding-window/Haar/SD2 (~650) + existing (213+339) + deep maps.

Also builds:
1. Leak-free 5-fold Group OOF Teacher logits on ALL 13,147 30-min pairs (for single-window KD!).
2. Pure single-window (phase-free & phase-aware) predictions on seed=18457 cal & test.
3. Paired 30-min predictions on seed=18457 cal & test.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import (
    CLINICAL_PATH,
    PUB_PATH,
    TRAIN_NPZ,
    eval_report,
    find_best_threshold,
    get_group_kfold,
    get_split,
    load_meta,
)

sys.path.insert(0, "D:/codabench/team")
from task3.deep_maps import CUTS  # noqa: E402

V2_PATH = "D:/codabench/task3_next/features_v2.npz"
MAPS_PATH = "D:/codabench/team/runs/task3/deep/maps.npy"
OUT_DIR = Path("D:/codabench/task3_next/runs")


def extract_map_stats():
    maps = np.load(MAPS_PATH, mmap_mode="r")
    n = maps.shape[0]
    layers = (3, 4, 9, 11, 12, 15, 17, 18)
    blocks = []
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        chunk = maps[s:e]
        row_b = []
        for k in layers:
            h = chunk[:, CUTS[k] : CUTS[k + 1], :].astype(np.float32)
            mu = h.mean(2)
            sd = h.std(2)
            h0 = h[:, :, :30].mean(2)
            h1 = h[:, :, 30:].mean(2)
            qm = h.reshape(e - s, h.shape[1], 4, 15).mean(3).max(2)
            row_b.extend([mu, sd, h1 - h0, qm])
        blocks.append(np.hstack(row_b).astype(np.float16))
    return np.vstack(blocks)


def fit_lgb(X, y, tr, ca, te, seeds=(42, 137, 2026), params_ovr=None):
    base = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.02,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 70,
        "feature_fraction": 0.25,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": 15.0,
        "n_jobs": 8,
        "verbose": -1,
    }
    if params_ovr:
        base.update(params_ovr)
    cs, ts, gains = [], [], []
    for sd in seeds:
        p = dict(base, seed=sd, feature_fraction_seed=sd + 1, bagging_seed=sd + 2)
        dtr = lgb.Dataset(X[tr], label=y[tr])
        dca = lgb.Dataset(X[ca], label=y[ca], reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=4000, valid_sets=[dca],
                      callbacks=[lgb.early_stopping(180, verbose=False)])
        cs.append(m.predict(X[ca], num_iteration=m.best_iteration, raw_score=True))
        ts.append(m.predict(X[te], num_iteration=m.best_iteration, raw_score=True))
        gains.append(m.feature_importance("gain"))
    return np.mean(cs, 0), np.mean(ts, 0), np.mean(gains, 0)


def fit_xgb(X, y, tr, ca, te, seeds=(42, 137)):
    import xgboost as xgb

    cs, ts = [], []
    for sd in seeds:
        m = xgb.XGBClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=15,
            subsample=0.80,
            colsample_bytree=0.22,
            reg_alpha=2.0,
            reg_lambda=18.0,
            gamma=0.3,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=180,
            random_state=sd,
            n_jobs=8,
        )
        m.fit(X[tr], y[tr], eval_set=[(X[ca], y[ca])], verbose=False)
        cs.append(m.predict(X[ca], output_margin=True))
        ts.append(m.predict(X[te], output_margin=True))
    return np.mean(cs, 0), np.mean(ts, 0)


def fit_cat(X, y, tr, ca, te, seeds=(42, 137)):
    from catboost import CatBoostClassifier

    cs, ts = [], []
    for sd in seeds:
        m = CatBoostClassifier(
            iterations=4500,
            learning_rate=0.025,
            depth=6,
            l2_leaf_reg=12.0,
            rsm=0.25,
            random_seed=sd,
            eval_metric="AUC",
            early_stopping_rounds=220,
            thread_count=8,
            verbose=0,
        )
        m.fit(X[tr], y[tr], eval_set=(X[ca], y[ca]), use_best_model=True)
        cs.append(m.predict(X[ca], prediction_type="RawFormulaVal"))
        ts.append(m.predict(X[te], prediction_type="RawFormulaVal"))
    return np.mean(cs, 0), np.mean(ts, 0)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    y, groups, align = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(groups)

    pub_l = logit(np.clip(np.load(PUB_PATH).astype(np.float32), 1e-6, 1.0 - 1e-6))
    c1 = np.load(CLINICAL_PATH)
    c2 = np.load(V2_PATH)
    z213 = np.load(TRAIN_NPZ)
    X_raw_tab = np.nan_to_num(
        np.hstack([c1["X"], c2["X"], z213["X"], meta["x339"]]).astype(np.float32),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    tab_names = [str(s) for s in c1["names"]] + [str(s) for s in c2["names"]] + [str(s) for s in z213["names"]] + [f"m339_{i}" for i in range(meta["x339"].shape[1])]
    print(f"Combined tabular shape: {X_raw_tab.shape} (c1={c1['X'].shape[1]}, c2={c2['X'].shape[1]})", flush=True)

    # Check if xgboost and catboost are available
    has_xgb, has_cat = False, False
    try:
        import xgboost  # noqa
        has_xgb = True
    except Exception:
        pass
    try:
        import catboost  # noqa
        has_cat = True
    except Exception:
        pass
    print(f"XGBoost={has_xgb}, CatBoost={has_cat}", flush=True)

    # 1. Pure tabular (NO official Task 3 logit, NO deep maps, NO phase!) — check pure V2 feature gain!
    ca_np, te_np, g_np = fit_lgb(X_raw_tab, y, tr, ca, te, seeds=(42, 137))
    eval_report(y[ca], expit(ca_np), align[ca], "LGB_v2_nophase CAL")
    eval_report(y[te], expit(te_np), align[te], "LGB_v2_nophase TE")
    top = np.argsort(g_np)[::-1][:20]
    print("  Top 20 V2 features (gain):", flush=True)
    for j in top:
        print(f"    {tab_names[j]:28s}: {g_np[j]:.1f}", flush=True)

    # 2. Extract deep map compact features + leak-free Ridge OOF + SVD PCA(96)
    print(f"[{time.time()-t0:.1f}s] Building deep map features...", flush=True)
    dm = extract_map_stats().astype(np.float32)
    mu_dm = dm[tr].mean(0)
    sd_dm = np.maximum(dm[tr].std(0), 1e-4)
    dm_z = np.clip((dm - mu_dm) / sd_dm, -6.0, 6.0)
    _, _, vt = np.linalg.svd(dm_z[tr[::2]], full_matrices=False)
    dm_pca = (dm_z @ vt[:96].T).astype(np.float32)

    # Multi-C ridge OOF on tr (group-safe 5-fold)
    dm_oof = np.zeros(len(y), dtype=np.float32)
    for ftr, fva in get_group_kfold(groups[tr], 5, 101):
        m = LogisticRegression(C=0.004, max_iter=300)
        m.fit(dm_z[tr[ftr]], y[tr[ftr]])
        dm_oof[tr[fva]] = m.decision_function(dm_z[tr[fva]])
    mf = LogisticRegression(C=0.004, max_iter=300).fit(dm_z[tr], y[tr])
    dm_oof[ca] = mf.decision_function(dm_z[ca])
    dm_oof[te] = mf.decision_function(dm_z[te])
    print(f"  DeepMap Ridge OOF: CAL={roc_auc_score(y[ca], dm_oof[ca]):.5f} TE={roc_auc_score(y[te], dm_oof[te]):.5f}", flush=True)

    # 3. Single-window FULL matrix (V1+V2+213+339 + pub_l + dm_oof + dm_pca + phase)
    X_s = np.hstack([X_raw_tab, align[:, None], pub_l[:, None], dm_oof[:, None], dm_pca])
    print(f"[{time.time()-t0:.1f}s] Training SINGLE-WINDOW LGB/XGB/CAT on {X_s.shape}...", flush=True)
    ca_lgb_s, te_lgb_s, _ = fit_lgb(X_s, y, tr, ca, te, seeds=(42, 137, 2026))
    eval_report(y[ca], expit(ca_lgb_s), align[ca], "LGB_v2_s20 CAL")
    eval_report(y[te], expit(te_lgb_s), align[te], "LGB_v2_s20 TE")

    save = {
        "cal_idx": ca, "test_idx": te,
        "lgb_nophase_cal": ca_np, "lgb_nophase_te": te_np,
        "lgb_s20_cal": ca_lgb_s, "lgb_s20_te": te_lgb_s,
        "dm_oof_cal": dm_oof[ca], "dm_oof_te": dm_oof[te],
    }

    if has_xgb:
        print(f"[{time.time()-t0:.1f}s] Training XGB_v2_s20...", flush=True)
        ca_x_s, te_x_s = fit_xgb(X_s, y, tr, ca, te, seeds=(42, 137))
        eval_report(y[ca], expit(ca_x_s), align[ca], "XGB_v2_s20 CAL")
        eval_report(y[te], expit(te_x_s), align[te], "XGB_v2_s20 TE")
        save["xgb_s20_cal"] = ca_x_s
        save["xgb_s20_te"] = te_x_s

    if has_cat:
        print(f"[{time.time()-t0:.1f}s] Training CAT_v2_s20...", flush=True)
        ca_c_s, te_c_s = fit_cat(X_s, y, tr, ca, te, seeds=(42, 137))
        eval_report(y[ca], expit(ca_c_s), align[ca], "CAT_v2_s20 CAL")
        eval_report(y[te], expit(te_c_s), align[te], "CAT_v2_s20 TE")
        save["cat_s20_cal"] = ca_c_s
        save["cat_s20_te"] = te_c_s

    # 4. PAIRED 30-MIN FULL (LGB + XGB + CAT + leak-free 5-fold OOF Teacher logits!)
    p_ord = np.lexsort((align, groups))
    gp = groups[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    ap = np.ones(len(gp), dtype=np.float32)
    tr_g, ca_g, te_g = set(groups[tr].tolist()), set(groups[ca].tolist()), set(groups[te].tolist())
    ptr = np.flatnonzero([g in tr_g for g in gp])
    pca = np.flatnonzero([g in ca_g for g in gp])
    pte = np.flatnonzero([g in te_g for g in gp])

    X_base_p = np.hstack([X_raw_tab, pub_l[:, None], dm_oof[:, None], dm_pca[:, :48]])
    X_pr = X_base_p[p_ord].reshape(-1, 2, X_base_p.shape[1])
    # Include [early, late, late-early for top summary scalars + pub + dm!]
    ppub = pub_l[p_ord].reshape(-1, 2)
    pdm = dm_oof[p_ord].reshape(-1, 2)
    Xp = np.hstack([
        X_pr[:, 0], X_pr[:, 1],
        (ppub[:, 1] - ppub[:, 0])[:, None],
        (pdm[:, 1] - pdm[:, 0])[:, None],
        np.maximum(ppub[:, 0], ppub[:, 1])[:, None],
        (0.2 * ppub[:, 0] + 0.8 * ppub[:, 1])[:, None],
        np.maximum(pdm[:, 0], pdm[:, 1])[:, None],
        (0.2 * pdm[:, 0] + 0.8 * pdm[:, 1])[:, None],
    ])
    print(f"[{time.time()-t0:.1f}s] Training PAIR30 LGB/XGB/CAT on {Xp.shape}...", flush=True)
    pc_l, pt_l, _ = fit_lgb(Xp, yp, ptr, pca, pte, seeds=(42, 137, 2026), params_ovr={"feature_fraction": 0.20, "lambda_l2": 20.0})
    eval_report(yp[pca], expit(pc_l), ap[pca], "LGB_v2_p30 CAL")
    eval_report(yp[pte], expit(pt_l), ap[pte], "LGB_v2_p30 TE")
    save["pair_groups"] = gp
    save["pair_cal_idx"] = pca
    save["pair_te_idx"] = pte
    save["lgb_p30_cal"] = pc_l
    save["lgb_p30_te"] = pt_l

    if has_xgb:
        pc_x, pt_x = fit_xgb(Xp, yp, ptr, pca, pte, seeds=(42, 137))
        eval_report(yp[pca], expit(pc_x), ap[pca], "XGB_v2_p30 CAL")
        eval_report(yp[pte], expit(pt_x), ap[pte], "XGB_v2_p30 TE")
        save["xgb_p30_cal"] = pc_x
        save["xgb_p30_te"] = pt_x

    if has_cat:
        pc_c, pt_c = fit_cat(Xp, yp, ptr, pca, pte, seeds=(42, 137))
        eval_report(yp[pca], expit(pc_c), ap[pca], "CAT_v2_p30 CAL")
        eval_report(yp[pte], expit(pt_c), ap[pte], "CAT_v2_p30 TE")
        save["cat_p30_cal"] = pc_c
        save["cat_p30_te"] = pt_c

    # 5. Leak-free 5-fold OOF Teacher logits on tr pairs (for clean single-window KD!)
    print(f"[{time.time()-t0:.1f}s] Building leak-free 5-fold OOF PAIR30 Teacher logits...", flush=True)
    teacher_oof = np.zeros(len(gp), dtype=np.float32)
    # Use 5-fold inside ptr ONLY (zero leakage from ca or te!)
    ptr_folds = get_group_kfold(gp[ptr], 5, 2027)
    for k, (ftr, fva) in enumerate(ptr_folds):
        dtr = lgb.Dataset(Xp[ptr[ftr]], label=yp[ptr[ftr]])
        dva = lgb.Dataset(Xp[ptr[fva]], label=yp[ptr[fva]], reference=dtr)
        m = lgb.train(
            {"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 31,
             "max_depth": 6, "min_child_samples": 70, "feature_fraction": 0.22,
             "bagging_fraction": 0.80, "bagging_freq": 1, "lambda_l1": 2.0, "lambda_l2": 18.0,
             "n_jobs": 8, "verbose": -1, "seed": 300 + k},
            dtr, num_boost_round=1800, valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        teacher_oof[ptr[fva]] = m.predict(Xp[ptr[fva]], num_iteration=m.best_iteration, raw_score=True)
    teacher_oof[pca] = pc_l
    teacher_oof[pte] = pt_l
    print(f"  OOF Teacher AUC on tr: {roc_auc_score(yp[ptr], teacher_oof[ptr]):.5f}", flush=True)
    np.savez(OUT_DIR / "teacher_oof_pair30.npz", groups=gp, logits=teacher_oof)
    np.savez(OUT_DIR / "gbdt_v2_suite.npz", **save)
    print(f"ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
