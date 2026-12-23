"""Ultra-macro real-adapted diverse tree/linear suite (ET, RF, LGB, HGB, Logistic) with strict 5-fold Group CV.

Trains directly on ultra-macro (>=5s) invariant features using:
- realonly (pure 239 real Task1Tool rows per fold -> exact real distribution, zero sim bias!)
- w25 (t1_phys_v2 prior + 25x upweighted in-fold real Task1Tool rows -> lower variance + exact real distribution!)
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler

sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")
from common import compute_metrics  # noqa: E402
from train_macro_ultra import ultra_macro_mask  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_FEATS_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_feats.npz")


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p)).astype(np.float32)


def main():
    t0 = time.time()
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds, y4 = gf["folds"], gf["y"].astype(np.int64)

    train_regs = ["t1_phys_v2", "t1_phys_v2_b", "t1_phys_v2_c"]
    eval_regs = ["clean", "t1_mild", "t1_phys_v2", "t1_hard", "t1_extreme"]
    feats = {}
    all_names = None
    for reg in sorted(set(train_regs + eval_regs)):
        d = np.load(CACHE_DIR / f"{reg}_feats.npz")
        feats[reg] = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        all_names = [str(s) for s in d["names"]]
    keep = ultra_macro_mask(all_names)
    names = [nm for nm, k in zip(all_names, keep) if k]
    for reg in feats:
        feats[reg] = feats[reg][:, keep]

    rf = np.load(REAL_FEATS_PATH)
    real_idx, real_y = rf["real_idx"], rf["y"].astype(np.int64)
    X_real = np.nan_to_num(rf["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)[:, keep]
    real_folds = folds[real_idx]

    m_names = ["et_ro", "rf_ro", "lgb_ro", "lr_rob_ro", "lr_rg_ro", "et_w25", "rf_w25", "lgb_w25", "hgb_w25"]
    real_oofs = {m: np.zeros(len(real_idx), dtype=np.float32) for m in m_names}
    reg_oofs = {m: {r: np.zeros(len(y4), dtype=np.float32) for r in eval_regs} for m in ("et_w25", "rf_w25", "lgb_w25", "hgb_w25")}
    bundle = {"names": names, "keep_mask": keep, "all_names": all_names, "folds": {}}

    for fold in range(5):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        rm_va = np.flatnonzero(real_folds == fold)
        rm_tr = np.flatnonzero(real_folds != fold)
        Xr_tr, yr_tr, Xr_va = X_real[rm_tr], real_y[rm_tr], X_real[rm_va]

        # Pure real-only models (exact real Task1Tool distribution, zero sim bias!)
        et_ro = ExtraTreesClassifier(n_estimators=400, max_depth=10, min_samples_leaf=5, max_features=0.22, n_jobs=5, random_state=100 + fold).fit(Xr_tr, yr_tr)
        real_oofs["et_ro"][rm_va] = _prob_to_logit(et_ro.predict_proba(Xr_va)[:, 1])

        rf_ro = RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.18, n_jobs=5, random_state=200 + fold).fit(Xr_tr, yr_tr)
        real_oofs["rf_ro"][rm_va] = _prob_to_logit(rf_ro.predict_proba(Xr_va)[:, 1])

        lgb_ro = [
            lgb.train(
                {"objective": "binary", "learning_rate": 0.03, "num_leaves": 7, "max_depth": 3,
                 "min_child_samples": 12, "feature_fraction": 0.18, "bagging_fraction": 0.80,
                 "bagging_freq": 1, "lambda_l1": 1.0, "lambda_l2": 12.0, "n_jobs": 5, "verbose": -1,
                 "seed": sd + fold},
                lgb.Dataset(Xr_tr, label=yr_tr), num_boost_round=180,
            )
            for sd in (42, 137, 2026)
        ]
        real_oofs["lgb_ro"][rm_va] = np.mean([m.predict(Xr_va, raw_score=True) for m in lgb_ro], axis=0)

        rs_r = RobustScaler().fit(Xr_tr)
        lr_rob_ro = LogisticRegression(C=0.006, max_iter=800).fit(np.clip(rs_r.transform(Xr_tr), -6, 6), yr_tr)
        real_oofs["lr_rob_ro"][rm_va] = lr_rob_ro.decision_function(np.clip(rs_r.transform(Xr_va), -6, 6))

        qt_r = QuantileTransformer(n_quantiles=min(200, len(Xr_tr)), output_distribution="normal", random_state=42 + fold).fit(Xr_tr)
        lr_rg_ro = LogisticRegression(C=0.006, max_iter=800).fit(np.clip(qt_r.transform(Xr_tr), -5, 5), yr_tr)
        real_oofs["lr_rg_ro"][rm_va] = lr_rg_ro.decision_function(np.clip(qt_r.transform(Xr_va), -5, 5))

        # Sim prior + 25x upweighted real Task1Tool rows!
        X_syn = np.vstack([feats[r][tr_idx] for r in train_regs])
        y_syn = np.concatenate([y4[tr_idx] for _ in train_regs])
        X_comb = np.vstack([X_syn, Xr_tr])
        y_comb = np.concatenate([y_syn, yr_tr])
        w_comb = np.concatenate([np.ones(len(X_syn), dtype=np.float32), np.full(len(Xr_tr), 25.0, dtype=np.float32)])

        et_w = ExtraTreesClassifier(n_estimators=320, max_depth=10, min_samples_leaf=8, max_features=0.22, n_jobs=5, random_state=300 + fold).fit(X_comb, y_comb, sample_weight=w_comb)
        real_oofs["et_w25"][rm_va] = _prob_to_logit(et_w.predict_proba(Xr_va)[:, 1])

        rf_w = RandomForestClassifier(n_estimators=260, max_depth=9, min_samples_leaf=10, max_features=0.18, n_jobs=5, random_state=400 + fold).fit(X_comb, y_comb, sample_weight=w_comb)
        real_oofs["rf_w25"][rm_va] = _prob_to_logit(rf_w.predict_proba(Xr_va)[:, 1])

        lgb_w = [
            lgb.train(
                {"objective": "binary", "learning_rate": 0.025, "num_leaves": 11, "max_depth": 4,
                 "min_child_samples": 40, "feature_fraction": 0.20, "bagging_fraction": 0.80,
                 "bagging_freq": 1, "lambda_l1": 2.5, "lambda_l2": 30.0, "n_jobs": 5, "verbose": -1,
                 "seed": sd + fold},
                lgb.Dataset(X_comb, label=y_comb, weight=w_comb), num_boost_round=320,
            )
            for sd in (42, 137)
        ]
        real_oofs["lgb_w25"][rm_va] = np.mean([m.predict(Xr_va, raw_score=True) for m in lgb_w], axis=0)

        hgb_w = HistGradientBoostingClassifier(
            learning_rate=0.025, max_iter=300, max_leaf_nodes=15, min_samples_leaf=45,
            l2_regularization=25.0, max_features=0.25, random_state=500 + fold,
        ).fit(X_comb, y_comb, sample_weight=w_comb)
        real_oofs["hgb_w25"][rm_va] = hgb_w.decision_function(Xr_va)

        for r in eval_regs:
            Xr = feats[r][va_idx]
            reg_oofs["et_w25"][r][va_idx] = _prob_to_logit(et_w.predict_proba(Xr)[:, 1])
            reg_oofs["rf_w25"][r][va_idx] = _prob_to_logit(rf_w.predict_proba(Xr)[:, 1])
            reg_oofs["lgb_w25"][r][va_idx] = np.mean([m.predict(Xr, raw_score=True) for m in lgb_w], axis=0)
            reg_oofs["hgb_w25"][r][va_idx] = hgb_w.decision_function(Xr)

        bundle["folds"][fold] = {
            "et_ro": et_ro, "rf_ro": rf_ro, "lgb_ro_str": [m.model_to_string() for m in lgb_ro],
            "rs_r": rs_r, "lr_rob_ro": lr_rob_ro, "qt_r": qt_r, "lr_rg_ro": lr_rg_ro,
            "et_w": et_w, "rf_w": rf_w, "lgb_w_str": [m.model_to_string() for m in lgb_w], "hgb_w": hgb_w,
        }
        print(f"  fold {fold} [{time.time()-t0:.1f}s] REAL: et_ro={roc_auc_score(real_y[rm_va], real_oofs['et_ro'][rm_va]):.4f} "
              f"rf_ro={roc_auc_score(real_y[rm_va], real_oofs['rf_ro'][rm_va]):.4f} lgb_ro={roc_auc_score(real_y[rm_va], real_oofs['lgb_ro'][rm_va]):.4f} "
              f"et_w={roc_auc_score(real_y[rm_va], real_oofs['et_w25'][rm_va]):.4f} rf_w={roc_auc_score(real_y[rm_va], real_oofs['rf_w25'][rm_va]):.4f} "
              f"lgb_w={roc_auc_score(real_y[rm_va], real_oofs['lgb_w25'][rm_va]):.4f}", flush=True)

    print("\n=== REAL DUS OOF (N=299, pos=110) Summary ===")
    summary = {}
    for m in m_names:
        rr = compute_metrics(real_y, expit(real_oofs[m]), 0.5)
        summary[m] = {"real_dus": rr}
        extra = ""
        if m in reg_oofs:
            p2 = compute_metrics(y4, expit(reg_oofs[m]["t1_phys_v2"]), 0.5)["auroc"]
            md = compute_metrics(y4, expit(reg_oofs[m]["t1_mild"]), 0.5)["auroc"]
            summary[m]["t1_phys_v2"] = p2
            summary[m]["t1_mild"] = md
            extra = f" | phys_v2={p2:.5f} mild={md:.5f}"
        print(f"  {m:14s}: AUC={rr['auroc']:.5f} AP={rr['ap']:.5f} F1={rr['f1']:.5f} nMCC={rr['nmcc']:.5f} Brier={rr['brier']:.5f}{extra}", flush=True)

    save_d = {"y": y4, "folds": folds, "real_idx": real_idx, "real_y": real_y}
    for m in m_names:
        save_d[f"{m}_real_dus"] = real_oofs[m]
        if m in reg_oofs:
            for r in eval_regs:
                save_d[f"{m}_{r}"] = reg_oofs[m][r]
    np.savez_compressed(RUN_DIR / "um_realboost_oof.npz", **save_d)
    with (RUN_DIR / "um_realboost_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)
    (RUN_DIR / "um_realboost_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
