"""Sim-to-real bulletproof Tabular Flow v2 (LightGBM, HistGB, RankGauss LR, TabResNet).

Fixes the two fatal sim-to-real failures uncovered on the 299 real Task 4 DUS recordings:
1. Uses exact measured nonlinear Task1Tool transfer curve (`t1_phys_v2` x 3 independent seeds = 9,048 rows)
   capturing <118 bpm deep-decel collapse to ~145+/-15 bpm, 0.78x slope shrinkage, bias, and colored AR error.
2. Drops ALL simulation-fragile exact-equality/flatness/cadence/missingness features
   (nat_*_flat, t1_flat*, t1_lin*, *_raw_miss, *_cov, *_zero*, *_low_bad, *_high_bad, *_grid*, gap_*).
   Zero peeking at real labels!

Supports `--add-real` (adds ONLY strict out-of-fold real Task 1 training rows inside each fold!).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")

from common import compute_metrics  # noqa: E402
from train_flow_gbdt import _fit_tabresnet, _pred_tabresnet  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")
REAL_FEATS_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_feats.npz")

BAD_SUBSTRS = (
    "flat", "lin_d2", "raw_miss", "_cov", "zero", "low_bad", "high_bad",
    "grid", "gap_", "dup_", "hold_", "stable_grid", "nat_d", "t1_flat",
    "t1_lin", "miss_", "drop_",
)


def robust_feature_mask(names: list[str]) -> np.ndarray:
    keep = np.ones(len(names), dtype=bool)
    for j, nm in enumerate(names):
        low = nm.lower()
        if any(tok in low for tok in BAD_SUBSTRS):
            keep[j] = False
        # Also drop exact native 1.818Hz update-grid duplicates (non-existent in Task 1 output)
        if low.startswith("nat_"):
            keep[j] = False
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-regimes", nargs="+", default=["t1_phys_v2", "t1_phys_v2_b", "t1_phys_v2_c", "t1_realcal"])
    ap.add_argument("--eval-regimes", nargs="+", default=["clean", "t1_mild", "t1_phys_v2", "t1_realcal", "t1_realcal_hard", "t1_hard", "t1_extreme"])
    ap.add_argument("--add-real", action="store_true", help="Include strictly in-fold real Task1Tool rows (w=real_weight)")
    ap.add_argument("--real-weight", type=float, default=3.5)
    ap.add_argument("--tag", default="tab_flow_v2")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--dev", default="cpu")
    args = ap.parse_args()

    t0 = time.time()
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds, groups, y4 = gf["folds"], gf["groups"], gf["y"].astype(np.int64)

    feats = {}
    all_names = None
    for reg in sorted(set(args.train_regimes + args.eval_regimes)):
        fp = CACHE_DIR / f"{reg}_feats.npz"
        if fp.exists():
            d = np.load(fp)
            feats[reg] = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            all_names = [str(s) for s in d["names"]]
    keep = robust_feature_mask(all_names)
    names = [nm for nm, k in zip(all_names, keep) if k]
    dropped = [nm for nm, k in zip(all_names, keep) if not k]
    print(f"Robust feature mask: kept {len(names)}/{len(all_names)} (dropped {len(dropped)} sim-fragile feats, e.g. {dropped[:8]})", flush=True)
    for reg in list(feats.keys()):
        feats[reg] = feats[reg][:, keep]

    rd = np.load(REAL_PATH)
    rf = np.load(REAL_FEATS_PATH)
    real_idx, real_y = rf["real_idx"], rf["y"].astype(np.int64)
    X_real = np.nan_to_num(rf["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)[:, keep]
    real_folds = folds[real_idx]

    models_names = ["lgb", "hgb", "lr_rg", "tabres"]
    eval_regs = [r for r in args.eval_regimes if r in feats]
    oofs = {m: {reg: np.zeros(len(y4), dtype=np.float32) for reg in eval_regs} for m in models_names}
    real_oofs = {m: np.zeros(len(real_idx), dtype=np.float32) for m in models_names}
    gain_sum = np.zeros(len(names), dtype=np.float64)
    bundle = {"names": names, "keep_mask": keep, "all_names": all_names, "folds": {}}

    for fold in range(5):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        tr_g = np.unique(groups[tr_idx])
        rng = np.random.default_rng(3027 + fold * 37)
        mon_g = set(rng.choice(tr_g, size=max(1, len(tr_g) // 8), replace=False).tolist())
        mon_m = np.array([g in mon_g for g in groups[tr_idx]])
        in_tr = tr_idx[~mon_m]
        in_va = tr_idx[mon_m]

        Xs_tr = [feats[r][in_tr] for r in args.train_regimes if r in feats]
        ys_tr = [y4[in_tr] for r in args.train_regimes if r in feats]
        ws_tr = [np.ones(len(in_tr), dtype=np.float32) for r in args.train_regimes if r in feats]
        Xs_va = [feats[r][in_va] for r in args.train_regimes if r in feats]
        ys_va = [y4[in_va] for r in args.train_regimes if r in feats]

        rm_va = np.flatnonzero(real_folds == fold)
        if args.add_real:
            # Strict leak-free: ONLY real records NOT in evaluation fold `fold`!
            rm_tr_all = np.flatnonzero(real_folds != fold)
            # Split real training rows cleanly into inner train vs inner monitor matching groups
            in_va_set = set(in_va.tolist())
            rm_in_tr = np.array([k for k in rm_tr_all if int(real_idx[k]) not in in_va_set], dtype=np.int64)
            rm_in_va = np.array([k for k in rm_tr_all if int(real_idx[k]) in in_va_set], dtype=np.int64)
            if len(rm_in_tr):
                Xs_tr.append(X_real[rm_in_tr])
                ys_tr.append(real_y[rm_in_tr])
                ws_tr.append(np.full(len(rm_in_tr), args.real_weight, dtype=np.float32))
            if len(rm_in_va):
                Xs_va.append(X_real[rm_in_va])
                ys_va.append(real_y[rm_in_va])

        X_tr_m = np.vstack(Xs_tr)
        y_tr_m = np.concatenate(ys_tr)
        w_tr_m = np.concatenate(ws_tr)
        X_va_m = np.vstack(Xs_va)
        y_va_m = np.concatenate(ys_va)

        print(f"\n--- [{args.tag}] Fold {fold}/4 | X_tr={X_tr_m.shape} X_va={X_va_m.shape} add_real={args.add_real} [{time.time()-t0:.1f}s] ---", flush=True)

        # 1. Multi-depth LightGBM (3 seeds, sample weights)
        lgb_models = []
        for sd, lv, dp, ff in [(42, 23, 6, 0.16), (137, 31, 7, 0.14), (2026, 15, 5, 0.22)]:
            p = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.02,
                "num_leaves": lv, "max_depth": dp, "min_child_samples": 45,
                "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
                "lambda_l1": 2.0, "lambda_l2": 22.0, "n_jobs": args.n_jobs, "verbose": -1,
                "seed": sd + fold, "feature_fraction_seed": sd + fold + 1, "bagging_seed": sd + fold + 2,
            }
            dtr = lgb.Dataset(X_tr_m, label=y_tr_m, weight=w_tr_m)
            dva = lgb.Dataset(X_va_m, label=y_va_m, reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(140, verbose=False)])
            lgb_models.append(m)
            gain_sum += m.feature_importance("gain") / 15.0
        for reg in eval_regs:
            oofs["lgb"][reg][va_idx] = np.mean([m.predict(feats[reg][va_idx], num_iteration=m.best_iteration, raw_score=True) for m in lgb_models], axis=0)
        if len(rm_va):
            real_oofs["lgb"][rm_va] = np.mean([m.predict(X_real[rm_va], num_iteration=m.best_iteration, raw_score=True) for m in lgb_models], axis=0)

        # 2. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(
            learning_rate=0.025, max_iter=550, max_leaf_nodes=23, min_samples_leaf=45,
            l2_regularization=18.0, max_features=0.22, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=35, random_state=42 + fold,
        )
        hgb.fit(X_tr_m, y_tr_m, sample_weight=w_tr_m)
        for reg in eval_regs:
            oofs["hgb"][reg][va_idx] = hgb.decision_function(feats[reg][va_idx])
        if len(rm_va):
            real_oofs["hgb"][rm_va] = hgb.decision_function(X_real[rm_va])

        # 3. RankGauss + LogisticRegression
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", subsample=20000, random_state=42 + fold)
        Xtr_q = np.clip(qt.fit_transform(X_tr_m), -5.0, 5.0).astype(np.float32)
        Xva_q = np.clip(qt.transform(X_va_m), -5.0, 5.0).astype(np.float32)
        lr_m = LogisticRegression(C=0.006, max_iter=800, solver="lbfgs")
        lr_m.fit(Xtr_q, y_tr_m, sample_weight=w_tr_m)
        for reg in eval_regs:
            oofs["lr_rg"][reg][va_idx] = lr_m.decision_function(np.clip(qt.transform(feats[reg][va_idx]), -5.0, 5.0).astype(np.float32))
        if len(rm_va):
            real_oofs["lr_rg"][rm_va] = lr_m.decision_function(np.clip(qt.transform(X_real[rm_va]), -5.0, 5.0).astype(np.float32))

        # 4. TabResNet (2 seeds)
        tr_states = _fit_tabresnet(Xtr_q, y_tr_m, Xva_q, y_va_m, seeds=(42 + fold, 137 + fold), dev_name=args.dev)
        for reg in eval_regs:
            oofs["tabres"][reg][va_idx] = _pred_tabresnet(tr_states, np.clip(qt.transform(feats[reg][va_idx]), -5.0, 5.0).astype(np.float32), Xtr_q.shape[1], dev_name=args.dev)
        if len(rm_va):
            real_oofs["tabres"][rm_va] = _pred_tabresnet(tr_states, np.clip(qt.transform(X_real[rm_va]), -5.0, 5.0).astype(np.float32), Xtr_q.shape[1], dev_name=args.dev)

        if len(rm_va):
            print(f"  REAL va fold {fold} (n={len(rm_va)}): "
                  f"lgb={roc_auc_score(real_y[rm_va], real_oofs['lgb'][rm_va]):.4f} "
                  f"hgb={roc_auc_score(real_y[rm_va], real_oofs['hgb'][rm_va]):.4f} "
                  f"lr={roc_auc_score(real_y[rm_va], real_oofs['lr_rg'][rm_va]):.4f} "
                  f"tres={roc_auc_score(real_y[rm_va], real_oofs['tabres'][rm_va]):.4f}", flush=True)

        bundle["folds"][fold] = {
            "lgb_str": [m.model_to_string() for m in lgb_models],
            "lgb_iter": [m.best_iteration for m in lgb_models],
            "hgb": hgb, "qt": qt, "lr": lr_m, "tabres_states": tr_states,
        }

    top_idx = np.argsort(gain_sum)[::-1][:15]
    print("\nTop 15 robust Flow v2 features:", [(names[i], round(float(gain_sum[i]), 1)) for i in top_idx], flush=True)

    summary = {}
    for m in models_names:
        summary[m] = {}
        print(f"\n=== [{args.tag}] OOF Summary: {m} ===", flush=True)
        for reg in eval_regs:
            r = compute_metrics(y4, expit(oofs[m][reg]), 0.5)
            summary[m][reg] = r
            print(f"  {reg:15s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)
        rr = compute_metrics(real_y, expit(real_oofs[m]), 0.5)
        summary[m]["real_dus"] = rr
        print(f"  {'REAL_DUS_OOF':15s}: AUC={rr['auroc']:.5f} AP={rr['ap']:.5f} F1@0.5={rr['f1']:.5f} nMCC@0.5={rr['nmcc']:.5f} Brier={rr['brier']:.5f} (p_mu={expit(real_oofs[m]).mean():.3f})", flush=True)

    save_d = {"y": y4, "folds": folds, "real_idx": real_idx, "real_y": real_y}
    for m in models_names:
        for reg in eval_regs:
            save_d[f"{m}_{reg}"] = oofs[m][reg]
        save_d[f"{m}_real_dus"] = real_oofs[m]
    np.savez_compressed(RUN_DIR / f"{args.tag}_oof.npz", **save_d)
    with (RUN_DIR / f"{args.tag}_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)
    (RUN_DIR / f"{args.tag}_metrics.json").write_text(json.dumps({"args": vars(args), "metrics": summary, "top15": [(names[i], float(gain_sum[i])) for i in top_idx]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
