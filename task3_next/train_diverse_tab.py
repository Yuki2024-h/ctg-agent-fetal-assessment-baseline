"""Diverse tabular model families + phase-specialized Early/Late experts (CPU, zero GPU touch).

Models tested on seed=18457 (fit=tr, select/early-stop=ca, evaluate=te):
1. Phase-specialized LightGBM (separate Early-only & Late-only models)
2. HistGradientBoostingClassifier (sklearn's distinct histogram engine)
3. ExtraTreesClassifier (randomized bagging — totally different variance profile!)
4. Kernel Nystroem + LogisticRegression on RankGauss-transformed clinical+V2+map features
5. All combined cleanly with V9_minute (single) and V10_paired / LGB_v2_p30 / TCNGRU (pair30)!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from common import (
    CLINICAL_PATH,
    PUB_PATH,
    TRAIN_NPZ,
    eval_report,
    get_group_kfold,
    get_split,
    load_meta,
)
from train_gbdt_v2 import V2_PATH, extract_map_stats

OUT_DIR = Path("D:/codabench/task3_next/runs")


def fit_lgb_simple(X_tr, y_tr, X_ca, y_ca, X_ev, seeds=(42, 137), ff=0.25, l2=18.0, leaves=31, mcs=60):
    cs, es = [], []
    for sd in seeds:
        p = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.02,
            "num_leaves": leaves, "max_depth": 6, "min_child_samples": mcs,
            "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
            "lambda_l1": 2.0, "lambda_l2": l2, "n_jobs": 8, "verbose": -1,
            "seed": sd, "feature_fraction_seed": sd + 1, "bagging_seed": sd + 2,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr)
        dca = lgb.Dataset(X_ca, label=y_ca, reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=3500, valid_sets=[dca],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        cs.append(m.predict(X_ca, num_iteration=m.best_iteration, raw_score=True))
        es.append(m.predict(X_ev, num_iteration=m.best_iteration, raw_score=True))
    return np.mean(cs, 0), np.mean(es, 0)


def main():
    t0 = time.time()
    meta = load_meta()
    y, groups, align = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(groups)
    pub_l = logit(np.clip(np.load(PUB_PATH).astype(np.float32), 1e-6, 1.0 - 1e-6))

    c1 = np.load(CLINICAL_PATH)["X"].astype(np.float32)
    c2 = np.load(V2_PATH)["X"].astype(np.float32)
    z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
    X_raw = np.nan_to_num(np.hstack([c1, c2, z213, meta["x339"]]).astype(np.float32))

    # Build deep map compact + SVD + OOF
    dm = extract_map_stats().astype(np.float32)
    mu_dm = dm[tr].mean(0)
    sd_dm = np.maximum(dm[tr].std(0), 1e-4)
    dm_z = np.clip((dm - mu_dm) / sd_dm, -6.0, 6.0)
    _, _, vt = np.linalg.svd(dm_z[tr[::2]], full_matrices=False)
    dm_pca = (dm_z @ vt[:96].T).astype(np.float32)
    # Use multi-C ridge OOF (average C=0.001, 0.004, 0.015) for extra robustness!
    dm_oof = np.zeros(len(y), dtype=np.float32)
    for ftr, fva in get_group_kfold(groups[tr], 5, 101):
        ps = []
        for C in (0.001, 0.004, 0.012):
            m = LogisticRegression(C=C, max_iter=300).fit(dm_z[tr[ftr]], y[tr[ftr]])
            ps.append(m.decision_function(dm_z[tr[fva]]))
        dm_oof[tr[fva]] = np.mean(ps, 0)
    cs_dm, ts_dm = [], []
    for C in (0.001, 0.004, 0.012):
        m = LogisticRegression(C=C, max_iter=300).fit(dm_z[tr], y[tr])
        cs_dm.append(m.decision_function(dm_z[ca]))
        ts_dm.append(m.decision_function(dm_z[te]))
    dm_oof[ca] = np.mean(cs_dm, 0)
    dm_oof[te] = np.mean(ts_dm, 0)

    X_s = np.hstack([X_raw, pub_l[:, None], dm_oof[:, None], dm_pca])
    print(f"[{time.time()-t0:.1f}s] Built X_s={X_s.shape}", flush=True)

    # 1. Phase-specialized LightGBM (Early-only, Late-only)
    ca_ph = np.zeros(len(ca), dtype=np.float32)
    te_ph = np.zeros(len(te), dtype=np.float32)
    for ph_val, tag in ((-1.0, "EARLY"), (1.0, "LATE")):
        m_tr = align[tr] == ph_val
        m_ca = align[ca] == ph_val
        m_te = align[te] == ph_val
        pc, pt = fit_lgb_simple(X_s[tr[m_tr]], y[tr[m_tr]], X_s[ca[m_ca]], y[ca[m_ca]], X_s[te[m_te]],
                                seeds=(42, 137, 2026), ff=0.22, l2=25.0, leaves=23, mcs=50)
        ca_ph[m_ca] = pc
        te_ph[m_te] = pt
        print(f"  Phase LGB {tag}: CAL={roc_auc_score(y[ca[m_ca]], pc):.5f} TE={roc_auc_score(y[te[m_te]], pt):.5f}", flush=True)
    eval_report(y[ca], expit(ca_ph), align[ca], "LGB_phase_split CAL")
    eval_report(y[te], expit(te_ph), align[te], "LGB_phase_split TE")

    # 2. ExtraTrees + HistGB on single window (with phase column)
    X_sp = np.hstack([X_s, align[:, None]])
    print(f"[{time.time()-t0:.1f}s] Fitting ExtraTreesClassifier (single)...", flush=True)
    et = ExtraTreesClassifier(n_estimators=500, max_depth=18, min_samples_leaf=8, max_features=0.12, n_jobs=8, random_state=42)
    et.fit(X_sp[tr], y[tr])
    et_ca = logit(np.clip(et.predict_proba(X_sp[ca])[:, 1], 1e-5, 1 - 1e-5))
    et_te = logit(np.clip(et.predict_proba(X_sp[te])[:, 1], 1e-5, 1 - 1e-5))
    eval_report(y[ca], expit(et_ca), align[ca], "ExtraTrees_s20 CAL")
    eval_report(y[te], expit(et_te), align[te], "ExtraTrees_s20 TE")

    print(f"[{time.time()-t0:.1f}s] Fitting HistGB (single)...", flush=True)
    hgb = HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.03, max_leaf_nodes=23, min_samples_leaf=70,
        l2_regularization=15.0, max_features=0.25, random_state=42, early_stopping=True,
        validation_fraction=0.12, n_iter_no_change=30,
    )
    hgb.fit(X_sp[tr], y[tr])
    hgb_ca = hgb.decision_function(X_sp[ca])
    hgb_te = hgb.decision_function(X_sp[te])
    eval_report(y[ca], expit(hgb_ca), align[ca], "HistGB_s20 CAL")
    eval_report(y[te], expit(hgb_te), align[te], "HistGB_s20 TE")

    # 3. RankGauss + Nystroem RBF Kernel LogisticRegression (single AND pair30!)
    print(f"[{time.time()-t0:.1f}s] Fitting RankGauss + Nystroem RBF Kernel LogReg...", flush=True)
    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42, subsample=10000)
    X_q_tr = qt.fit_transform(X_sp[tr]).astype(np.float32)
    X_q_ca = qt.transform(X_sp[ca]).astype(np.float32)
    X_q_te = qt.transform(X_sp[te]).astype(np.float32)
    # Pure linear L2 on RankGauss
    lr_q = LogisticRegression(C=0.002, max_iter=400).fit(X_q_tr, y[tr])
    lrq_ca = lr_q.decision_function(X_q_ca)
    lrq_te = lr_q.decision_function(X_q_te)
    eval_report(y[ca], expit(lrq_ca), align[ca], "RankGauss_LR_s20 CAL")
    eval_report(y[te], expit(lrq_te), align[te], "RankGauss_LR_s20 TE")
    # Also kernel Nystroem on top 300 PCA dims of RankGauss!
    _, _, vq = np.linalg.svd(X_q_tr[::2], full_matrices=False)
    P_tr = X_q_tr @ vq[:256].T
    P_ca = X_q_ca @ vq[:256].T
    P_te = X_q_te @ vq[:256].T
    nys = Nystroem(kernel="rbf", gamma=1.0 / 600.0, n_components=1200, random_state=42)
    K_tr = nys.fit_transform(P_tr)
    K_ca = nys.transform(P_ca)
    K_te = nys.transform(P_te)
    lr_k = LogisticRegression(C=0.15, max_iter=400).fit(K_tr, y[tr])
    lrk_ca = lr_k.decision_function(K_ca)
    lrk_te = lr_k.decision_function(K_te)
    eval_report(y[ca], expit(lrk_ca), align[ca], "RBF_Nystroem_s20 CAL")
    eval_report(y[te], expit(lrk_te), align[te], "RBF_Nystroem_s20 TE")

    # 4. Pair30 RankGauss + RBF Nystroem + ExtraTrees!
    p_ord = np.lexsort((align, groups))
    gp = groups[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    tr_g, ca_g, te_g = set(groups[tr].tolist()), set(groups[ca].tolist()), set(groups[te].tolist())
    ptr = np.flatnonzero([g in tr_g for g in gp])
    pca = np.flatnonzero([g in ca_g for g in gp])
    pte = np.flatnonzero([g in te_g for g in gp])

    X_base_p = np.hstack([X_raw, pub_l[:, None], dm_oof[:, None], dm_pca[:, :48]])
    X_pr = X_base_p[p_ord].reshape(-1, 2, X_base_p.shape[1])
    ppub = pub_l[p_ord].reshape(-1, 2)
    pdm = dm_oof[p_ord].reshape(-1, 2)
    Xp = np.hstack([X_pr[:, 0], X_pr[:, 1], (ppub[:, 1] - ppub[:, 0])[:, None], (pdm[:, 1] - pdm[:, 0])[:, None],
                    (0.2 * ppub[:, 0] + 0.8 * ppub[:, 1])[:, None], (0.2 * pdm[:, 0] + 0.8 * pdm[:, 1])[:, None]])

    print(f"[{time.time()-t0:.1f}s] Fitting PAIR30 RankGauss_LR + RBF_Nystroem + ExtraTrees...", flush=True)
    qt_p = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42, subsample=9000)
    Xpq_tr = qt_p.fit_transform(Xp[ptr]).astype(np.float32)
    Xpq_ca = qt_p.transform(Xp[pca]).astype(np.float32)
    Xpq_te = qt_p.transform(Xp[pte]).astype(np.float32)

    lr_pq = LogisticRegression(C=0.001, max_iter=400).fit(Xpq_tr, yp[ptr])
    lrpq_ca, lrpq_te = lr_pq.decision_function(Xpq_ca), lr_pq.decision_function(Xpq_te)
    eval_report(yp[pca], expit(lrpq_ca), np.ones(len(pca)), "RankGauss_LR_p30 CAL")
    eval_report(yp[pte], expit(lrpq_te), np.ones(len(pte)), "RankGauss_LR_p30 TE")

    _, _, vqp = np.linalg.svd(Xpq_tr[::2], full_matrices=False)
    Pp_tr, Pp_ca, Pp_te = Xpq_tr @ vqp[:256].T, Xpq_ca @ vqp[:256].T, Xpq_te @ vqp[:256].T
    nys_p = Nystroem(kernel="rbf", gamma=1.0 / 600.0, n_components=1200, random_state=42)
    Kp_tr, Kp_ca, Kp_te = nys_p.fit_transform(Pp_tr), nys_p.transform(Pp_ca), nys_p.transform(Pp_te)
    lr_kp = LogisticRegression(C=0.15, max_iter=400).fit(Kp_tr, yp[ptr])
    lrkp_ca, lrkp_te = lr_kp.decision_function(Kp_ca), lr_kp.decision_function(Kp_te)
    eval_report(yp[pca], expit(lrkp_ca), np.ones(len(pca)), "RBF_Nystroem_p30 CAL")
    eval_report(yp[pte], expit(lrkp_te), np.ones(len(pte)), "RBF_Nystroem_p30 TE")

    # Add Pure DeepMap + Full 19-layer RankGauss? Even stronger — fit ExtraTrees on Xp!
    et_p = ExtraTreesClassifier(n_estimators=500, max_depth=18, min_samples_leaf=6, max_features=0.10, n_jobs=8, random_state=42)
    et_p.fit(Xp[ptr], yp[ptr])
    etp_ca = logit(np.clip(et_p.predict_proba(Xp[pca])[:, 1], 1e-5, 1 - 1e-5))
    etp_te = logit(np.clip(et_p.predict_proba(Xp[pte])[:, 1], 1e-5, 1 - 1e-5))
    eval_report(yp[pca], expit(etp_ca), np.ones(len(pca)), "ExtraTrees_p30 CAL")
    eval_report(yp[pte], expit(etp_te), np.ones(len(pte)), "ExtraTrees_p30 TE")

    np.savez(
        OUT_DIR / "diverse_tabular.npz",
        cal_idx=ca, test_idx=te,
        lgb_phase_cal=ca_ph, lgb_phase_te=te_ph,
        et_s20_cal=et_ca, et_s20_te=et_te,
        hgb_s20_cal=hgb_ca, hgb_s20_te=hgb_te,
        lrq_s20_cal=lrq_ca, lrq_s20_te=lrq_te,
        lrk_s20_cal=lrk_ca, lrk_s20_te=lrk_te,
        pair_cal_idx=pca, pair_te_idx=pte,
        lrq_p30_cal=lrpq_ca, lrq_p30_te=lrpq_te,
        lrk_p30_cal=lrkp_ca, lrk_p30_te=lrkp_te,
        et_p30_cal=etp_ca, et_p30_te=etp_te,
    )
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
