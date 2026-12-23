"""Macro-only (>= 2s scale) sim-to-real invariant Tabular Flow models (LightGBM, HistGB, Ridge LR, TabResNet).

Root-cause insight from real Task1Tool physics:
- Task1Tool outputs 3.75s-smoothed / 0.75s-step signals with stride=3 micro-texture, peak-interval rounding,
  and <118 bpm collapse -> ~145+/-15 bpm.
- Any 0.25s-1.5s feature (haar1/2, ad_*, d1/d2/d4, sd1, stv, perm_en, tkeo, sp4_*, nat_*, flat/lin/zero/miss)
  encodes simulator artifacts rather than fetal physiology and detonates sim-to-real transfer.
- Pure macro obstetric features (all_q*, tachy/brady, 5s-120s block means, 2m-10m sliding-window SD/IQR/SD2,
  Poincare lag >=16 (>=4s), Haar >=4 (>=4s), baseline-residual dips, Task2 macro probs) are PHYSICALLY
  INVARIANT between real Task1Tool and simulated t1_phys_v2!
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
from sklearn.preprocessing import QuantileTransformer, RobustScaler

sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")

from common import compute_metrics  # noqa: E402
from train_flow_gbdt import _fit_tabresnet, _pred_tabresnet  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")
REAL_FEATS_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_feats.npz")

DROP_TOKS = (
    "flat", "lin_d2", "raw_miss", "_cov", "zero", "low_bad", "high_bad", "grid", "gap_",
    "dup_", "hold_", "nat_", "miss_", "drop_", "haar1_", "haar2_", "haar3_",
    "ad_", "d1_", "d2_", "d4_", "d8_", "sd1", "stv", "perm", "tkeo", "sp4_", "sp2_",
    "jump_", "p4_sd1_", "p4_sd2_1_", "p4_sd2_2_", "p4_sd2_4_", "p4_sd2_8_",
    "rmssd", "sdsd", "pnn", "hf_", "vhf_", "lhr", "lf_hf", "nonlin_ad",
    "t1_sm_ad", "p4_ratio_1", "p4_ratio_2", "p4_ratio_4", "ent",
)


def macro_mask(names: list[str]) -> np.ndarray:
    keep = np.ones(len(names), dtype=bool)
    for j, nm in enumerate(names):
        low = nm.lower()
        if any(t in low for t in DROP_TOKS):
            keep[j] = False
        # Keep only lag >= 16 (>=4s) Poincare features if p4_
        if low.startswith("p4_") and any(low.endswith(f"_{k}") for k in ("1", "2", "4", "8")):
            keep[j] = False
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-regimes", nargs="+", default=["t1_phys_v2", "t1_phys_v2_b", "t1_phys_v2_c"])
    ap.add_argument("--eval-regimes", nargs="+", default=["clean", "t1_mild", "t1_phys_v2", "t1_realcal", "t1_hard", "t1_extreme"])
    ap.add_argument("--add-real", action="store_true")
    ap.add_argument("--real-weight", type=float, default=5.0)
    ap.add_argument("--tag", default="macro_flow_0s")
    ap.add_argument("--n-jobs", type=int, default=5)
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
    keep = macro_mask(all_names)
    names = [nm for nm, k in zip(all_names, keep) if k]
    print(f"Macro-invariant features kept: {len(names)}/{len(all_names)}", flush=True)
    for reg in list(feats.keys()):
        feats[reg] = feats[reg][:, keep]

    rf = np.load(REAL_FEATS_PATH)
    real_idx, real_y = rf["real_idx"], rf["y"].astype(np.int64)
    X_real = np.nan_to_num(rf["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)[:, keep]
    real_folds = folds[real_idx]

    models_names = ["lgb", "hgb", "lr_rob", "lr_rg"]
    eval_regs = [r for r in args.eval_regimes if r in feats]
    oofs = {m: {reg: np.zeros(len(y4), dtype=np.float32) for reg in eval_regs} for m in models_names}
    real_oofs = {m: np.zeros(len(real_idx), dtype=np.float32) for m in models_names}
    gain_sum = np.zeros(len(names), dtype=np.float64)
    bundle = {"names": names, "keep_mask": keep, "all_names": all_names, "folds": {}}

    for fold in range(5):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        tr_g = np.unique(groups[tr_idx])
        rng = np.random.default_rng(5027 + fold * 41)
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
            in_va_set = set(in_va.tolist())
            rm_tr_all = np.flatnonzero(real_folds != fold)
            rm_in_tr = np.array([k for k in rm_tr_all if int(real_idx[k]) not in in_va_set], dtype=np.int64)
            rm_in_va = np.array([k for k in rm_tr_all if int(real_idx[k]) in in_va_set], dtype=np.int64)
            if len(rm_in_tr):
                Xs_tr.append(X_real[rm_in_tr]); ys_tr.append(real_y[rm_in_tr])
                ws_tr.append(np.full(len(rm_in_tr), args.real_weight, dtype=np.float32))
            if len(rm_in_va):
                Xs_va.append(X_real[rm_in_va]); ys_va.append(real_y[rm_in_va])

        X_tr_m = np.vstack(Xs_tr); y_tr_m = np.concatenate(ys_tr); w_tr_m = np.concatenate(ws_tr)
        X_va_m = np.vstack(Xs_va); y_va_m = np.concatenate(ys_va)

        lgb_ms = []
        for sd, lv, dp, ff in [(42, 15, 5, 0.20), (137, 23, 6, 0.16), (2026, 7, 4, 0.25)]:
            p = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.02,
                "num_leaves": lv, "max_depth": dp, "min_child_samples": 55,
                "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
                "lambda_l1": 3.0, "lambda_l2": 30.0, "n_jobs": args.n_jobs, "verbose": -1,
                "seed": sd + fold, "feature_fraction_seed": sd + fold + 1, "bagging_seed": sd + fold + 2,
            }
            dtr = lgb.Dataset(X_tr_m, label=y_tr_m, weight=w_tr_m)
            dva = lgb.Dataset(X_va_m, label=y_va_m, reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)])
            lgb_ms.append(m)
            gain_sum += m.feature_importance("gain") / 15.0
        for reg in eval_regs:
            oofs["lgb"][reg][va_idx] = np.mean([m.predict(feats[reg][va_idx], num_iteration=m.best_iteration, raw_score=True) for m in lgb_ms], axis=0)
        if len(rm_va):
            real_oofs["lgb"][rm_va] = np.mean([m.predict(X_real[rm_va], num_iteration=m.best_iteration, raw_score=True) for m in lgb_ms], axis=0)

        hgb = HistGradientBoostingClassifier(
            learning_rate=0.025, max_iter=500, max_leaf_nodes=15, min_samples_leaf=55,
            l2_regularization=25.0, max_features=0.25, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=30, random_state=42 + fold,
        )
        hgb.fit(X_tr_m, y_tr_m, sample_weight=w_tr_m)
        for reg in eval_regs:
            oofs["hgb"][reg][va_idx] = hgb.decision_function(feats[reg][va_idx])
        if len(rm_va):
            real_oofs["hgb"][rm_va] = hgb.decision_function(X_real[rm_va])

        # RobustScaler + heavily regularized LogisticRegression (preserves linear amplitude of q99/tachy!)
        rs = RobustScaler()
        Xtr_r = np.clip(rs.fit_transform(X_tr_m), -6.0, 6.0).astype(np.float32)
        lr_rob = LogisticRegression(C=0.004, max_iter=800, solver="lbfgs").fit(Xtr_r, y_tr_m, sample_weight=w_tr_m)
        for reg in eval_regs:
            oofs["lr_rob"][reg][va_idx] = lr_rob.decision_function(np.clip(rs.transform(feats[reg][va_idx]), -6.0, 6.0).astype(np.float32))
        if len(rm_va):
            real_oofs["lr_rob"][rm_va] = lr_rob.decision_function(np.clip(rs.transform(X_real[rm_va]), -6.0, 6.0).astype(np.float32))

        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", subsample=20000, random_state=42 + fold)
        Xtr_q = np.clip(qt.fit_transform(X_tr_m), -5.0, 5.0).astype(np.float32)
        lr_rg = LogisticRegression(C=0.004, max_iter=800, solver="lbfgs").fit(Xtr_q, y_tr_m, sample_weight=w_tr_m)
        for reg in eval_regs:
            oofs["lr_rg"][reg][va_idx] = lr_rg.decision_function(np.clip(qt.transform(feats[reg][va_idx]), -5.0, 5.0).astype(np.float32))
        if len(rm_va):
            real_oofs["lr_rg"][rm_va] = lr_rg.decision_function(np.clip(qt.transform(X_real[rm_va]), -5.0, 5.0).astype(np.float32))

        bundle["folds"][fold] = {
            "lgb_str": [m.model_to_string() for m in lgb_ms],
            "lgb_iter": [m.best_iteration for m in lgb_ms],
            "hgb": hgb, "rs": rs, "lr_rob": lr_rob, "qt": qt, "lr_rg": lr_rg,
        }
        print(f"  [{args.tag}] fold {fold} [{time.time()-t0:.1f}s] REAL AUC: lgb={roc_auc_score(real_y[rm_va], real_oofs['lgb'][rm_va]):.4f} hgb={roc_auc_score(real_y[rm_va], real_oofs['hgb'][rm_va]):.4f} lr_rob={roc_auc_score(real_y[rm_va], real_oofs['lr_rob'][rm_va]):.4f} lr_rg={roc_auc_score(real_y[rm_va], real_oofs['lr_rg'][rm_va]):.4f}", flush=True)

    top_idx = np.argsort(gain_sum)[::-1][:15]
    print("Top 15 macro features:", [(names[i], round(float(gain_sum[i]), 1)) for i in top_idx], flush=True)
    summary = {}
    for m in models_names:
        summary[m] = {}
        print(f"\n=== [{args.tag}] {m} ===", flush=True)
        for reg in eval_regs:
            r = compute_metrics(y4, expit(oofs[m][reg]), 0.5)
            summary[m][reg] = r
            print(f"  {reg:14s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)
        rr = compute_metrics(real_y, expit(real_oofs[m]), 0.5)
        summary[m]["real_dus"] = rr
        print(f"  {'REAL_DUS_OOF':14s}: AUC={rr['auroc']:.5f} AP={rr['ap']:.5f} F1@0.5={rr['f1']:.5f} nMCC@0.5={rr['nmcc']:.5f} Brier={rr['brier']:.5f} (p_mu={expit(real_oofs[m]).mean():.3f})", flush=True)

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
