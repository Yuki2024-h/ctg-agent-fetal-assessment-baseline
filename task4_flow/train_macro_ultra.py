"""Ultra-macro (>= 5s) sim-to-real invariant tabular models + strong real-DUS adaptation (strict 5-fold OOF).

Also removes `rise_`/`fall_`/`l4_`/`l8_` (short-scale diff residuals that slipped into macro_flow)
and compares real_weight=12 + pure-real-only 5-fold CV linear/ExtraTrees/LGB models.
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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler

sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")
from common import compute_metrics  # noqa: E402
from train_flow_macro_tab import macro_mask  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_FEATS_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_feats.npz")

EXTRA_DROP = ("rise_ge", "fall_ge", "rise_max", "fall_max", "l4_", "l8_", "haar4_", "res1m_d")


def ultra_macro_mask(names: list[str]) -> np.ndarray:
    m = macro_mask(names)
    for j, nm in enumerate(names):
        low = nm.lower()
        if any(t in low for t in EXTRA_DROP):
            m[j] = False
    return m


def main():
    t0 = time.time()
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds, groups, y4 = gf["folds"], gf["groups"], gf["y"].astype(np.int64)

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
    print(f"Ultra-macro features kept: {len(names)}/{len(all_names)}", flush=True)
    for reg in feats:
        feats[reg] = feats[reg][:, keep]

    rf = np.load(REAL_FEATS_PATH)
    real_idx, real_y = rf["real_idx"], rf["y"].astype(np.int64)
    X_real = np.nan_to_num(rf["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)[:, keep]
    real_folds = folds[real_idx]

    m_names = ["um_lr_rob_w12", "um_lr_rob_realonly", "um_lr_rg_w12", "um_lgb_w12", "um_et_w12", "um_lr_rob_w0"]
    oofs = {m: {r: np.zeros(len(y4), dtype=np.float32) for r in eval_regs} for m in m_names}
    real_oofs = {m: np.zeros(len(real_idx), dtype=np.float32) for m in m_names}
    bundle = {"names": names, "keep_mask": keep, "all_names": all_names, "folds": {}}

    for fold in range(5):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        rm_va = np.flatnonzero(real_folds == fold)
        rm_tr = np.flatnonzero(real_folds != fold)

        X_syn = np.vstack([feats[r][tr_idx] for r in train_regs])
        y_syn = np.concatenate([y4[tr_idx] for _ in train_regs])
        X_comb = np.vstack([X_syn, X_real[rm_tr]])
        y_comb = np.concatenate([y_syn, real_y[rm_tr]])
        w_comb = np.concatenate([np.ones(len(X_syn), dtype=np.float32), np.full(len(rm_tr), 12.0, dtype=np.float32)])

        # 1. Pure sim RobustScaler LR (w=0)
        rs0 = RobustScaler().fit(X_syn)
        lr0 = LogisticRegression(C=0.003, max_iter=800).fit(np.clip(rs0.transform(X_syn), -6, 6), y_syn)
        for r in eval_regs:
            oofs["um_lr_rob_w0"][r][va_idx] = lr0.decision_function(np.clip(rs0.transform(feats[r][va_idx]), -6, 6))
        real_oofs["um_lr_rob_w0"][rm_va] = lr0.decision_function(np.clip(rs0.transform(X_real[rm_va]), -6, 6))

        # 2. Heavy real-weighted RobustScaler LR (w=12)
        rs = RobustScaler().fit(X_comb)
        Xc_r = np.clip(rs.transform(X_comb), -6, 6).astype(np.float32)
        lr_w12 = LogisticRegression(C=0.003, max_iter=800).fit(Xc_r, y_comb, sample_weight=w_comb)
        for r in eval_regs:
            oofs["um_lr_rob_w12"][r][va_idx] = lr_w12.decision_function(np.clip(rs.transform(feats[r][va_idx]), -6, 6))
        real_oofs["um_lr_rob_w12"][rm_va] = lr_w12.decision_function(np.clip(rs.transform(X_real[rm_va]), -6, 6))

        # 3. Pure real-only RobustScaler LR (strictly rm_tr!)
        rs_r = RobustScaler().fit(X_real[rm_tr])
        lr_ro = LogisticRegression(C=0.008, max_iter=800).fit(np.clip(rs_r.transform(X_real[rm_tr]), -6, 6), real_y[rm_tr])
        for r in eval_regs:
            oofs["um_lr_rob_realonly"][r][va_idx] = lr_ro.decision_function(np.clip(rs_r.transform(feats[r][va_idx]), -6, 6))
        real_oofs["um_lr_rob_realonly"][rm_va] = lr_ro.decision_function(np.clip(rs_r.transform(X_real[rm_va]), -6, 6))

        # 4. Heavy real-weighted RankGauss LR (w=12)
        qt = QuantileTransformer(n_quantiles=400, output_distribution="normal", subsample=15000, random_state=42 + fold).fit(X_comb)
        Xc_q = np.clip(qt.transform(X_comb), -5, 5).astype(np.float32)
        lr_q = LogisticRegression(C=0.003, max_iter=800).fit(Xc_q, y_comb, sample_weight=w_comb)
        for r in eval_regs:
            oofs["um_lr_rg_w12"][r][va_idx] = lr_q.decision_function(np.clip(qt.transform(feats[r][va_idx]), -5, 5))
        real_oofs["um_lr_rg_w12"][rm_va] = lr_q.decision_function(np.clip(qt.transform(X_real[rm_va]), -5, 5))

        # 5. Ultra-regularized shallow LGB (w=12, fixed conservative rounds = zero inner-split waste!)
        lgb_ms = []
        for sd in (42, 137):
            dtr = lgb.Dataset(X_comb, label=y_comb, weight=w_comb)
            m = lgb.train(
                {"objective": "binary", "learning_rate": 0.025, "num_leaves": 11, "max_depth": 4,
                 "min_child_samples": 45, "feature_fraction": 0.22, "bagging_fraction": 0.80,
                 "bagging_freq": 1, "lambda_l1": 3.0, "lambda_l2": 35.0, "n_jobs": 5, "verbose": -1,
                 "seed": sd + fold},
                dtr, num_boost_round=300,
            )
            lgb_ms.append(m)
        for r in eval_regs:
            oofs["um_lgb_w12"][r][va_idx] = np.mean([m.predict(feats[r][va_idx], raw_score=True) for m in lgb_ms], axis=0)
        real_oofs["um_lgb_w12"][rm_va] = np.mean([m.predict(X_real[rm_va], raw_score=True) for m in lgb_ms], axis=0)

        # 6. ExtraTrees (w=12)
        et = ExtraTreesClassifier(n_estimators=220, max_depth=10, min_samples_leaf=12, max_features=0.20, n_jobs=5, random_state=42 + fold)
        et.fit(X_comb, y_comb, sample_weight=w_comb)
        for r in eval_regs:
            p = np.clip(et.predict_proba(feats[r][va_idx])[:, 1], 1e-5, 1 - 1e-5)
            oofs["um_et_w12"][r][va_idx] = np.log(p / (1 - p))
        pr = np.clip(et.predict_proba(X_real[rm_va])[:, 1], 1e-5, 1 - 1e-5)
        real_oofs["um_et_w12"][rm_va] = np.log(pr / (1 - pr))

        bundle["folds"][fold] = {
            "rs": rs, "lr_w12": lr_w12, "rs_r": rs_r, "lr_ro": lr_ro,
            "qt": qt, "lr_q": lr_q, "lgb_str": [m.model_to_string() for m in lgb_ms], "et": et,
        }
        print(f"  fold {fold} [{time.time()-t0:.1f}s] REAL AUC: w0={roc_auc_score(real_y[rm_va], real_oofs['um_lr_rob_w0'][rm_va]):.4f} "
              f"w12={roc_auc_score(real_y[rm_va], real_oofs['um_lr_rob_w12'][rm_va]):.4f} "
              f"ro={roc_auc_score(real_y[rm_va], real_oofs['um_lr_rob_realonly'][rm_va]):.4f} "
              f"rg={roc_auc_score(real_y[rm_va], real_oofs['um_lr_rg_w12'][rm_va]):.4f} "
              f"lgb={roc_auc_score(real_y[rm_va], real_oofs['um_lgb_w12'][rm_va]):.4f} "
              f"et={roc_auc_score(real_y[rm_va], real_oofs['um_et_w12'][rm_va]):.4f}", flush=True)

    print("\n=== REAL DUS OOF (N=299, pos=110) Summary ===")
    summary = {}
    for m in m_names:
        rr = compute_metrics(real_y, expit(real_oofs[m]), 0.5)
        summary[m] = {"real_dus": rr, **{r: compute_metrics(y4, expit(oofs[m][r]), 0.5) for r in eval_regs}}
        print(f"  {m:20s}: REAL AUC={rr['auroc']:.5f} AP={rr['ap']:.5f} F1={rr['f1']:.5f} nMCC={rr['nmcc']:.5f} Brier={rr['brier']:.5f} | phys_v2={summary[m]['t1_phys_v2']['auroc']:.5f} mild={summary[m]['t1_mild']['auroc']:.5f}", flush=True)

    save_d = {"y": y4, "folds": folds, "real_idx": real_idx, "real_y": real_y}
    for m in m_names:
        for r in eval_regs:
            save_d[f"{m}_{r}"] = oofs[m][r]
        save_d[f"{m}_real_dus"] = real_oofs[m]
    np.savez_compressed(RUN_DIR / "ultra_macro_oof.npz", **save_d)
    with (RUN_DIR / "ultra_macro_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)
    (RUN_DIR / "ultra_macro_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
