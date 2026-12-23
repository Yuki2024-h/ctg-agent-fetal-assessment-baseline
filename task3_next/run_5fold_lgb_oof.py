"""5-fold Group CV (seed=77731) verification across all 26,294 windows / 13,147 pairs.

Compares apples-to-apples:
- Pure from-scratch V1+V2 clinical + Task2-seg features (NO official Task3 CNN!)
- With official Task3-native logit + deep maps (matching V10's exact comparison protocol!)
- Both single-window 20-min AND paired 30-min!
"""

from __future__ import annotations

import time
import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from common import (
    CLINICAL_PATH,
    PUB_PATH,
    TRAIN_NPZ,
    eval_report,
    get_group_kfold,
    load_meta,
)
from train_gbdt_v2 import V2_PATH


def run_cv_lgb(X, y, groups, align, label, ff=0.25, l2=18.0, leaves=31, mcs=70, split_phase=False):
    folds = get_group_kfold(groups, n_splits=5, seed=77731)
    oof = np.zeros(len(y), dtype=np.float64)
    for k, (tr, va) in enumerate(folds):
        p = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.025,
            "num_leaves": leaves, "max_depth": 6, "min_child_samples": mcs,
            "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
            "lambda_l1": 2.0, "lambda_l2": l2, "n_jobs": 8, "verbose": -1,
            "seed": 500 + k, "feature_fraction_seed": 600 + k, "bagging_seed": 700 + k,
        }
        if split_phase:
            for pv in (-1.0, 1.0):
                mtr = tr[align[tr] == pv]
                mva = va[align[va] == pv]
                dtr = lgb.Dataset(X[mtr], label=y[mtr])
                dva = lgb.Dataset(X[mva], label=y[mva], reference=dtr)
                m = lgb.train(p, dtr, num_boost_round=2200, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(120, verbose=False)])
                oof[mva] = m.predict(X[mva], num_iteration=m.best_iteration, raw_score=True)
        else:
            dtr = lgb.Dataset(X[tr], label=y[tr])
            dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=2200, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(120, verbose=False)])
            oof[va] = m.predict(X[va], num_iteration=m.best_iteration, raw_score=True)
    fold_aucs = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    res = eval_report(y, expit(oof), align, f"5F_{label}")
    print(f"    folds: {[round(x, 5) for x in fold_aucs]} | mean={np.mean(fold_aucs):.5f}", flush=True)
    return oof, res, fold_aucs


def main():
    t0 = time.time()
    meta = load_meta()
    y, groups, align = meta["y"], meta["groups"], meta["alignment"]
    pub_l = logit(np.clip(np.load(PUB_PATH).astype(np.float32), 1e-6, 1.0 - 1e-6))

    c1 = np.load(CLINICAL_PATH)["X"].astype(np.float32)
    c2 = np.load(V2_PATH)["X"].astype(np.float32)
    z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
    X_pure = np.nan_to_num(np.hstack([c1, c2, z213, meta["x339"]]).astype(np.float32))
    print(f"Loaded X_pure={X_pure.shape}", flush=True)

    # Official baseline on 5-fold (matches V10's 0.84307!)
    eval_report(y, expit(pub_l), align, "5F_official_native")

    # 1. Single-window pure (no official Task3!)
    oof_sp, _, _ = run_cv_lgb(X_pure, y, groups, align, "s20_pure_phase", split_phase=True)
    # 2. Single-window + official_native
    X_pub = np.hstack([X_pure, pub_l[:, None]])
    oof_sn, _, _ = run_cv_lgb(X_pub, y, groups, align, "s20_pub_phase", split_phase=True)

    # 3. Paired 30-min pure vs +official_native
    p_ord = np.lexsort((align, groups))
    gp = groups[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    ap = np.ones(len(gp), dtype=np.float32)
    ppub = pub_l[p_ord].reshape(-1, 2)
    Xp_pure = X_pure[p_ord].reshape(-1, 2, X_pure.shape[1])
    Xp_pure = np.hstack([Xp_pure[:, 0], Xp_pure[:, 1]])
    oof_pp, _, _ = run_cv_lgb(Xp_pure, yp, gp, ap, "p30_pure", ff=0.20, l2=20.0)

    Xp_pub = np.hstack([Xp_pure, ppub, (ppub[:, 1] - ppub[:, 0])[:, None], (0.2 * ppub[:, 0] + 0.8 * ppub[:, 1])[:, None]])
    oof_pn, _, _ = run_cv_lgb(Xp_pub, yp, gp, ap, "p30_pub", ff=0.20, l2=20.0)

    np.savez(
        "D:/codabench/task3_next/runs/cv5_lgb_v2.npz",
        oof_s20_pure=oof_sp, oof_s20_pub=oof_sn,
        oof_p30_pure=oof_pp, oof_p30_pub=oof_pn,
        pair_groups=gp, pair_y=yp,
    )
    print(f"5-fold CV done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
