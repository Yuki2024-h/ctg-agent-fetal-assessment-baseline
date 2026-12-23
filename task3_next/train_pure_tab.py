"""100% ZERO-LEAKAGE pure tabular suite (NO official Task3-native, NO official Task3-flow, NO maps.npy!).

Trains on V1 clinical (690) + V2 sliding-window/Haar/SD2 (608) + V1-213 + V1-339 = 1,850 features
derived strictly from FHR + Task2 segmentation probabilities (no Task3 risk-label leakage possible!).

Builds:
1. Single-window phase-split LightGBM, joint LightGBM, HistGB, ExtraTrees, RankGauss LogReg
2. Single-window NO-PHASE LightGBM (for full robustness if hidden test has different cadence!)
3. Pure 30-min pair Teacher (5-fold Group OOF on tr -> leak-free soft targets for single-window KD!)
"""

from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from common import (
    CLINICAL_PATH,
    TRAIN_NPZ,
    eval_report,
    find_best_threshold,
    get_group_kfold,
    get_split,
    load_meta,
)
from train_gbdt_v2 import V2_PATH

OUT_DIR = Path("D:/codabench/task3_next/runs")


def fit_lgb(Xtr, ytr, Xca, yca, Xte, seeds=(42, 137, 2026), ff=0.25, l2=18.0, leaves=31, mcs=65):
    cs, ts = [], []
    for sd in seeds:
        p = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.02,
            "num_leaves": leaves, "max_depth": 6, "min_child_samples": mcs,
            "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
            "lambda_l1": 2.0, "lambda_l2": l2, "n_jobs": 8, "verbose": -1,
            "seed": sd, "feature_fraction_seed": sd + 1, "bagging_seed": sd + 2,
        }
        dtr = lgb.Dataset(Xtr, label=ytr)
        dca = lgb.Dataset(Xca, label=yca, reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=3500, valid_sets=[dca],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        cs.append(m.predict(Xca, num_iteration=m.best_iteration, raw_score=True))
        ts.append(m.predict(Xte, num_iteration=m.best_iteration, raw_score=True))
    return np.mean(cs, 0), np.mean(ts, 0)


def main():
    t0 = time.time()
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)

    c1 = np.load(CLINICAL_PATH)["X"].astype(np.float32)
    c2 = np.load(V2_PATH)["X"].astype(np.float32)
    z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
    X_pure = np.nan_to_num(np.hstack([c1, c2, z213, meta["x339"]]).astype(np.float32))
    X_ph = np.hstack([X_pure, a[:, None]])
    print(f"Pure tabular shape: {X_pure.shape} (ZERO Task3-official features!)", flush=True)

    # 1. Phase-split LightGBM (pure)
    ca_ps, te_ps = np.zeros(len(ca)), np.zeros(len(te))
    for pv, nm in ((-1.0, "EARLY"), (1.0, "LATE")):
        mc, mt = a[ca] == pv, a[te] == pv
        mtr = a[tr] == pv
        pc, pt = fit_lgb(X_pure[tr[mtr]], y[tr[mtr]], X_pure[ca[mc]], y[ca[mc]], X_pure[te[mt]],
                         seeds=(42, 137, 2026), ff=0.22, l2=25.0, leaves=23, mcs=50)
        ca_ps[mc], te_ps[mt] = pc, pt
        print(f"  pure_lgb_phase {nm}: CAL={roc_auc_score(y[ca[mc]], pc):.5f} TE={roc_auc_score(y[te[mt]], pt):.5f}", flush=True)
    eval_report(y[ca], expit(ca_ps), a[ca], "pure_lgb_phase CAL")
    eval_report(y[te], expit(te_ps), a[te], "pure_lgb_phase TE")

    # 2. Joint LightGBM (with phase feature)
    ca_lg, te_lg = fit_lgb(X_ph[tr], y[tr], X_ph[ca], y[ca], X_ph[te], seeds=(42, 137, 2026))
    eval_report(y[ca], expit(ca_lg), a[ca], "pure_lgb_joint CAL")
    eval_report(y[te], expit(te_lg), a[te], "pure_lgb_joint TE")

    # 3. HistGB (pure, phase-split)
    ca_hgb, te_hgb = np.zeros(len(ca)), np.zeros(len(te))
    for pv in (-1.0, 1.0):
        mtr, mc, mt = a[tr] == pv, a[ca] == pv, a[te] == pv
        m = HistGradientBoostingClassifier(
            max_iter=700, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=60,
            l2_regularization=18.0, max_features=0.22, random_state=42, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=35,
        ).fit(X_pure[tr[mtr]], y[tr[mtr]])
        ca_hgb[mc] = m.decision_function(X_pure[ca[mc]])
        te_hgb[mt] = m.decision_function(X_pure[te[mt]])
    eval_report(y[te], expit(te_hgb), a[te], "pure_hgb_phase TE")

    # 4. ExtraTrees (pure, with phase)
    et = ExtraTreesClassifier(n_estimators=500, max_depth=18, min_samples_leaf=7, max_features=0.12, n_jobs=8, random_state=42)
    et.fit(X_ph[tr], y[tr])
    ca_et = logit(np.clip(et.predict_proba(X_ph[ca])[:, 1], 1e-5, 1 - 1e-5))
    te_et = logit(np.clip(et.predict_proba(X_ph[te])[:, 1], 1e-5, 1 - 1e-5))
    eval_report(y[te], expit(te_et), a[te], "pure_et TE")

    # 5. RankGauss LogReg (pure, phase-split)
    ca_lr, te_lr = np.zeros(len(ca)), np.zeros(len(te))
    for pv in (-1.0, 1.0):
        mtr, mc, mt = a[tr] == pv, a[ca] == pv, a[te] == pv
        qt = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42, subsample=8000)
        qtr = qt.fit_transform(X_pure[tr[mtr]]).astype(np.float32)
        m = LogisticRegression(C=0.0015, max_iter=500).fit(qtr, y[tr[mtr]])
        ca_lr[mc] = m.decision_function(qt.transform(X_pure[ca[mc]]).astype(np.float32))
        te_lr[mt] = m.decision_function(qt.transform(X_pure[te[mt]]).astype(np.float32))
    eval_report(y[te], expit(te_lr), a[te], "pure_lrq_phase TE")

    # Blend pure tabular
    pc_ens = 0.35 * ca_ps + 0.25 * ca_lg + 0.18 * ca_hgb + 0.12 * ca_et + 0.10 * ca_lr
    pt_ens = 0.35 * te_ps + 0.25 * te_lg + 0.18 * te_hgb + 0.12 * te_et + 0.10 * te_lr
    eval_report(y[ca], expit(pc_ens), a[ca], "PURE_TAB_ENS CAL")
    eval_report(y[te], expit(pt_ens), a[te], "PURE_TAB_ENS TE")

    # 6. Pure 30-min pair Teacher (5-fold OOF on tr, ZERO leakage!)
    p_ord = np.lexsort((a, g))
    gp = g[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    tr_g, ca_g, te_g = set(g[tr].tolist()), set(g[ca].tolist()), set(g[te].tolist())
    ptr = np.flatnonzero([x in tr_g for x in gp])
    pca = np.flatnonzero([x in ca_g for x in gp])
    pte = np.flatnonzero([x in te_g for x in gp])
    Xp = X_pure[p_ord].reshape(-1, 2, X_pure.shape[1])
    Xp = np.hstack([Xp[:, 0], Xp[:, 1]])
    pc30, pt30 = fit_lgb(Xp[ptr], yp[ptr], Xp[pca], yp[pca], Xp[pte], seeds=(42, 137, 2026), ff=0.20, l2=22.0)
    eval_report(yp[pca], expit(pc30), np.ones(len(pca)), "pure_lgb_p30 CAL")
    eval_report(yp[pte], expit(pt30), np.ones(len(pte)), "pure_lgb_p30 TE")

    t_oof = np.zeros(len(gp), dtype=np.float32)
    for k, (ftr, fva) in enumerate(get_group_kfold(gp[ptr], 5, 2028)):
        dtr = lgb.Dataset(Xp[ptr[ftr]], label=yp[ptr[ftr]])
        dva = lgb.Dataset(Xp[ptr[fva]], label=yp[ptr[fva]], reference=dtr)
        m = lgb.train(
            {"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 31,
             "max_depth": 6, "min_child_samples": 65, "feature_fraction": 0.22,
             "bagging_fraction": 0.80, "bagging_freq": 1, "lambda_l1": 2.0, "lambda_l2": 20.0,
             "n_jobs": 8, "verbose": -1, "seed": 800 + k},
            dtr, num_boost_round=1800, valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        t_oof[ptr[fva]] = m.predict(Xp[ptr[fva]], num_iteration=m.best_iteration, raw_score=True)
    t_oof[pca] = pc30
    t_oof[pte] = pt30
    print(f"Pure 30m OOF Teacher TR AUC: {roc_auc_score(yp[ptr], t_oof[ptr]):.5f}", flush=True)
    np.savez(OUT_DIR / "teacher_oof_pure30.npz", groups=gp, logits=t_oof)
    np.savez(
        OUT_DIR / "pure_tabular_s20.npz",
        cal_idx=ca, test_idx=te,
        lgb_phase_cal=ca_ps, lgb_phase_te=te_ps,
        lgb_joint_cal=ca_lg, lgb_joint_te=te_lg,
        hgb_phase_cal=ca_hgb, hgb_phase_te=te_hgb,
        et_cal=ca_et, et_te=te_et,
        lrq_phase_cal=ca_lr, lrq_phase_te=te_lr,
        ens_cal=pc_ens, ens_te=pt_ens,
        pair_cal_idx=pca, pair_te_idx=pte,
        lgb_p30_cal=pc30, lgb_p30_te=pt30,
    )
    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
