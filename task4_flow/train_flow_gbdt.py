"""Train strictly leak-free phase-free Tabular Flow models (LightGBM, HistGB, RankGauss LR, TabResNet)
using V1+V2+V3+BlockMu+FlowArtifact features across Task 4 5-fold Group CV.

Trains on multi-regime augmented Task 4 fold-train features (clean + t1_mild + t1_hard + t1_glitch),
plus optionally zero-leakage Task 3 features, and evaluates STRICTLY out-of-fold on:
- ALL 6 simulated Task 4 regimes (clean, t1_mild, t1_hard, t1_extreme, t1_glitch, t1_wide_smooth)
- real_dus_eval.npz (TRUE Task1Tool outputs on real Task 4 .wav files!)
Saves full models per fold for clean offline Docker inference!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")

from common import compute_metrics  # noqa: E402
from extract_t4_features import extract_matrix  # noqa: E402
from flow_models import pairwise_auc_loss  # noqa: E402
from train_tab_resnet import TabResNet  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
RUN_DIR.mkdir(parents=True, exist_ok=True)
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")
REAL_FEATS_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_feats.npz")


def _fit_tabresnet(Xtr, ytr, Xva, yva, seeds=(42, 137), epochs=26, bs=128, lr=8e-4, wd=5e-2, dev_name="cuda"):
    dev = torch.device(dev_name if torch.cuda.is_available() else "cpu")
    Xtr_t = torch.from_numpy(Xtr).to(dev)
    ytr_t = torch.from_numpy(ytr).float().to(dev)
    Xva_t = torch.from_numpy(Xva).to(dev)
    states = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = TabResNet(Xtr.shape[1], dim=256, n_blocks=2, dropout=0.40).to(dev)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        tot = math.ceil(len(Xtr) / bs) * epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot, eta_min=lr * 0.03)
        best_auc, best_st = -1.0, None
        rng = np.random.default_rng(sd)
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(Xtr))
            for s in range(0, len(perm), bs):
                bi = perm[s : s + bs]
                if len(bi) < 8:
                    continue
                xb = Xtr_t[bi]
                yb = ytr_t[bi]
                if rng.random() < 0.5:
                    lam = float(rng.beta(0.4, 0.4))
                    pi = torch.randperm(len(bi), device=dev)
                    xb = lam * xb + (1 - lam) * xb[pi]
                    ym = lam * yb + (1 - lam) * yb[pi]
                else:
                    ym = yb
                ym_s = ym * 0.96 + 0.02
                opt.zero_grad(set_to_none=True)
                z = model(xb)
                loss = F.binary_cross_entropy_with_logits(z, ym_s) + 0.15 * pairwise_auc_loss(z, yb)
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.98).add_(pm, alpha=0.02)
            net_ev = ema if ep >= 5 else model
            net_ev.eval()
            with torch.inference_mode():
                pv = net_ev(Xva_t).cpu().numpy()
            auc = roc_auc_score(yva, pv)
            if auc > best_auc:
                best_auc = auc
                best_st = {k: v.cpu().clone() for k, v in net_ev.state_dict().items()}
        states.append(best_st)
    return states


def _pred_tabresnet(states, X, in_dim, dev_name="cuda"):
    dev = torch.device(dev_name if torch.cuda.is_available() else "cpu")
    Xt = torch.from_numpy(X).to(dev)
    out = np.zeros(len(X), dtype=np.float64)
    for st in states:
        m = TabResNet(in_dim, dim=256, n_blocks=2, dropout=0.40).to(dev)
        m.load_state_dict(st)
        m.eval()
        with torch.inference_mode():
            out += m(Xt).cpu().numpy()
    return (out / len(states)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-regimes", nargs="+", default=["clean", "t1_mild", "t1_realcal", "t1_realcal_hard", "t1_hard"])
    ap.add_argument("--eval-regimes", nargs="+", default=["clean", "t1_mild", "t1_realcal", "t1_realcal_hard", "t1_hard", "t1_extreme"])
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--tag", default="tab_flow_v1")
    ap.add_argument("--no-real", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds, groups, y4 = gf["folds"], gf["groups"], gf["y"].astype(np.int64)

    feats = {}
    names = None
    for reg in sorted(set(args.train_regimes + args.eval_regimes)):
        fp = CACHE_DIR / f"{reg}_feats.npz"
        if fp.exists():
            d = np.load(fp)
            feats[reg] = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            names = [str(s) for s in d["names"]]
            print(f"Loaded {reg}: {feats[reg].shape}", flush=True)

    has_real = (not args.no_real) and REAL_PATH.exists()
    if has_real:
        rd = np.load(REAL_PATH)
        real_idx, real_y = rd["real_idx"], rd["y"].astype(np.int64)
        if REAL_FEATS_PATH.exists() and len(np.load(REAL_FEATS_PATH)["X"]) == len(real_idx):
            X_real = np.nan_to_num(np.load(REAL_FEATS_PATH)["X"].astype(np.float32))
        else:
            print(f"Extracting features for {len(real_idx)} real DUS Task1Tool outputs...", flush=True)
            _, X_real = extract_matrix(rd["t1_fhr"].astype(np.float32), rd["probs2"].astype(np.float32), n_jobs=args.n_jobs)
            np.savez_compressed(REAL_FEATS_PATH, X=X_real.astype(np.float32), y=real_y, real_idx=real_idx)
    else:
        X_real = real_idx = real_y = None

    models_names = ["lgb", "hgb", "lr_rg", "tabres"]
    oofs = {m: {reg: np.zeros(len(y4), dtype=np.float32) for reg in args.eval_regimes if reg in feats} for m in models_names}
    real_oofs = {m: np.zeros(len(real_idx), dtype=np.float32) for m in models_names} if has_real else {}
    gain_sum = np.zeros(len(names), dtype=np.float64)
    bundle = {"names": names, "folds": {}}

    # Note: remove raw t1_raw_miss if always 0 on simulated/real fill_fhr? Actually keep — it's 0 on filled signals!
    for fold in range(5):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        tr_g = np.unique(groups[tr_idx])
        rng = np.random.default_rng(2027 + fold * 31)
        mon_g = set(rng.choice(tr_g, size=max(1, len(tr_g) // 8), replace=False).tolist())
        mon_m = np.array([g in mon_g for g in groups[tr_idx]])
        in_tr = tr_idx[~mon_m]
        in_va = tr_idx[mon_m]

        # Stack multi-regime training features strictly from in_tr!
        X_tr_m = np.vstack([feats[r][in_tr] for r in args.train_regimes if r in feats])
        y_tr_m = np.concatenate([y4[in_tr] for r in args.train_regimes if r in feats])
        X_va_m = np.vstack([feats[r][in_va] for r in args.train_regimes if r in feats])
        y_va_m = np.concatenate([y4[in_va] for r in args.train_regimes if r in feats])

        print(f"\n--- Fold {fold}/4 | X_tr={X_tr_m.shape} X_va={X_va_m.shape} [{time.time()-t0:.1f}s] ---", flush=True)

        # 1. Multi-depth LightGBM (3 seeds)
        lgb_models = []
        for sd, lv, dp, ff in [(42, 23, 6, 0.16), (137, 31, 7, 0.14), (2026, 15, 5, 0.20)]:
            p = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.02,
                "num_leaves": lv, "max_depth": dp, "min_child_samples": 40,
                "feature_fraction": ff, "bagging_fraction": 0.80, "bagging_freq": 1,
                "lambda_l1": 1.5, "lambda_l2": 18.0, "n_jobs": args.n_jobs, "verbose": -1,
                "seed": sd + fold, "feature_fraction_seed": sd + fold + 1, "bagging_seed": sd + fold + 2,
            }
            dtr = lgb.Dataset(X_tr_m, label=y_tr_m)
            dva = lgb.Dataset(X_va_m, label=y_va_m, reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=3500, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
            lgb_models.append(m)
            gain_sum += m.feature_importance("gain") / 15.0
        for reg in oofs["lgb"]:
            oofs["lgb"][reg][va_idx] = np.mean([m.predict(feats[reg][va_idx], num_iteration=m.best_iteration, raw_score=True) for m in lgb_models], axis=0)
        if has_real:
            rm = np.flatnonzero(folds[real_idx] == fold)
            if len(rm):
                real_oofs["lgb"][rm] = np.mean([m.predict(X_real[rm], num_iteration=m.best_iteration, raw_score=True) for m in lgb_models], axis=0)
        print(f"  lgb  va_hard={roc_auc_score(y4[va_idx], oofs['lgb']['t1_hard'][va_idx]):.5f}", flush=True)

        # 2. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(
            learning_rate=0.025, max_iter=600, max_leaf_nodes=23, min_samples_leaf=40,
            l2_regularization=12.0, max_features=0.25, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=35, random_state=42 + fold,
        )
        hgb.fit(X_tr_m, y_tr_m)
        for reg in oofs["hgb"]:
            oofs["hgb"][reg][va_idx] = hgb.decision_function(feats[reg][va_idx])
        if has_real and len(rm):
            real_oofs["hgb"][rm] = hgb.decision_function(X_real[rm])
        print(f"  hgb  va_hard={roc_auc_score(y4[va_idx], oofs['hgb']['t1_hard'][va_idx]):.5f}", flush=True)

        # 3. RankGauss + LogisticRegression (fitted strictly on in_tr!)
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", subsample=20000, random_state=42 + fold)
        Xtr_q = np.clip(qt.fit_transform(X_tr_m), -5.0, 5.0).astype(np.float32)
        Xva_q = np.clip(qt.transform(X_va_m), -5.0, 5.0).astype(np.float32)
        lr_m = LogisticRegression(C=0.008, max_iter=800, solver="lbfgs")
        lr_m.fit(Xtr_q, y_tr_m)
        for reg in oofs["lr_rg"]:
            oofs["lr_rg"][reg][va_idx] = lr_m.decision_function(np.clip(qt.transform(feats[reg][va_idx]), -5.0, 5.0).astype(np.float32))
        if has_real and len(rm):
            real_oofs["lr_rg"][rm] = lr_m.decision_function(np.clip(qt.transform(X_real[rm]), -5.0, 5.0).astype(np.float32))
        print(f"  lr   va_hard={roc_auc_score(y4[va_idx], oofs['lr_rg']['t1_hard'][va_idx]):.5f}", flush=True)

        # 4. TabResNet (2 seeds)
        tr_states = _fit_tabresnet(Xtr_q, y_tr_m, Xva_q, y_va_m, seeds=(42 + fold, 137 + fold))
        for reg in oofs["tabres"]:
            oofs["tabres"][reg][va_idx] = _pred_tabresnet(tr_states, np.clip(qt.transform(feats[reg][va_idx]), -5.0, 5.0).astype(np.float32), Xtr_q.shape[1])
        if has_real and len(rm):
            real_oofs["tabres"][rm] = _pred_tabresnet(tr_states, np.clip(qt.transform(X_real[rm]), -5.0, 5.0).astype(np.float32), Xtr_q.shape[1])
        print(f"  tres va_hard={roc_auc_score(y4[va_idx], oofs['tabres']['t1_hard'][va_idx]):.5f}", flush=True)

        # Save fold bundle for standalone inference
        bundle["folds"][fold] = {
            "lgb_str": [m.model_to_string() for m in lgb_models],
            "lgb_iter": [m.best_iteration for m in lgb_models],
            "hgb": hgb,
            "qt": qt,
            "lr": lr_m,
            "tabres_states": tr_states,
        }

    top_idx = np.argsort(gain_sum)[::-1][:20]
    print("\nTop 20 Task 4 Flow GBDT features:", [(names[i], round(float(gain_sum[i]), 1)) for i in top_idx], flush=True)

    summary = {}
    for m in models_names:
        print(f"\n=== OOF Summary: {m} ===", flush=True)
        summary[m] = {}
        for reg, lg in oofs[m].items():
            r = compute_metrics(y4, expit(lg), 0.5)
            summary[m][reg] = r
            print(f"  {reg:14s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)
        if has_real:
            r = compute_metrics(real_y, expit(real_oofs[m]), 0.5)
            summary[m]["real_dus"] = r
            print(f"  {'REAL_DUS_OOF':14s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)

    save_d = {"y": y4, "folds": folds}
    for m in models_names:
        for reg, lg in oofs[m].items():
            save_d[f"{m}_{reg}"] = lg
        if has_real:
            save_d[f"{m}_real_dus"] = real_oofs[m]
    if has_real:
        save_d["real_idx"] = real_idx
        save_d["real_y"] = real_y
    np.savez_compressed(RUN_DIR / f"{args.tag}_oof.npz", **save_d)
    with (RUN_DIR / f"{args.tag}_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)
    (RUN_DIR / f"{args.tag}_metrics.json").write_text(json.dumps({"args": vars(args), "metrics": summary, "top20": [(names[i], float(gain_sum[i])) for i in top_idx]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
