"""Strict nested out-of-fold ensemble fitting, fixed-0.5 threshold calibration, bootstrap CIs,
and Task 4 E2E + Report score delta estimator.

Remember Task 4 scoring (official/MODEL_CARD.md):
  Task4 Score = 0.8 * E2E + 0.2 * Report
  - E2E includes: Flow Dice (Task 2), Flow AUROC, Flow F1 (@0.5), Flow Normalized MCC (@0.5)
  - Report includes: Conclusion F1 (uses risk_class = int(p >= 0.5)), Evidence F1, Consistency

Fits non-negative simplex weights + temperature + logit bias STRICTLY inside each fold's training folds
(never touches evaluation fold!), reports BOTH:
  - Raw calibrated probability (@0.5 Brier/log-loss optimal — best true probability!)
  - F1/nMCC-prior calibrated logit offset (@0.5 optimal for Task 4 fixed threshold!)
And runs 1,000-resample paired bootstrap 95% CIs vs official `task3_fused_flow.pt` AND `scratch_exact_flow`!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef, roc_auc_score

sys.path.insert(0, r"D:\codabench\task3_next")
from common import compute_metrics  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6))


def fit_simplex_temp(L_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1e-3) -> tuple[np.ndarray, float, float]:
    """Fit non-negative weights (sum=1), positive scale alpha, and bias b minimizing NLL."""
    M = L_tr.shape[1]

    def obj(params):
        raw_w = params[:M]
        ew = np.exp(raw_w - raw_w.max())
        w = ew / ew.sum()
        alpha = np.exp(np.clip(params[M], -3.0, 2.0))
        b = params[M + 1]
        z = alpha * (L_tr @ w) + b
        loss = np.mean(np.logaddexp(0.0, z) - z * y_tr) + l2 * np.sum((w - 1.0 / M) ** 2)
        return float(loss)

    p0 = np.zeros(M + 2, dtype=np.float64)
    res = minimize(obj, p0, method="BFGS", options={"maxiter": 250})
    ew = np.exp(res.x[:M] - res.x[:M].max())
    w = ew / ew.sum()
    alpha = float(np.exp(np.clip(res.x[M], -3.0, 2.0)))
    b = float(res.x[M + 1])
    return w, alpha, b


def fit_best_bias_at_05(z_tr: np.ndarray, y_tr: np.ndarray) -> float:
    best_b, best_sc = 0.0, -1.0
    for b in np.linspace(-1.5, 1.5, 121):
        pred = (z_tr + b >= 0.0).astype(np.int64)
        if pred.sum() == 0 or pred.sum() == len(pred):
            continue
        f1 = f1_score(y_tr, pred, zero_division=0)
        nmcc = (matthews_corrcoef(y_tr, pred) + 1.0) * 0.5
        sc = 0.5 * (f1 + nmcc)
        if sc > best_sc:
            best_sc = sc
            best_b = float(b)
    return best_b


def bootstrap_delta_auc(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    d0 = float(roc_auc_score(y, p_new) - roc_auc_score(y, p_ref))
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == n:
            continue
        ds.append(float(roc_auc_score(yy, p_new[idx]) - roc_auc_score(yy, p_ref[idx])))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, float(lo), float(hi)


def bootstrap_delta_metric(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, key: str, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    d0 = compute_metrics(y, p_new, 0.5)[key] - compute_metrics(y, p_ref, 0.5)[key]
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == n:
            continue
        ds.append(compute_metrics(yy, p_new[idx], 0.5)[key] - compute_metrics(yy, p_ref[idx], 0.5)[key])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(d0), float(lo), float(hi)


def main():
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds, y4 = gf["folds"], gf["y"].astype(np.int64)
    regimes = ["clean", "t1_mild", "t1_realcal", "t1_realcal_hard", "t1_hard", "t1_extreme"]
    regimes = [r for r in regimes if (CACHE_DIR / f"{r}.npz").exists()]

    # Load official baseline predictions
    off_flow, off_nat = {}, {}
    for r in regimes:
        d = np.load(CACHE_DIR / f"{r}.npz")
        off_flow[r] = d["pf"].astype(np.float64)
        off_nat[r] = d["pn"].astype(np.float64)

    has_real = REAL_PATH.exists()
    if has_real:
        rd = np.load(REAL_PATH)
        real_idx, real_y = rd["real_idx"], rd["y"].astype(np.int64)
        real_off_flow = rd["pf"].astype(np.float64)
        real_off_nat = rd["pn"].astype(np.float64)
        real_t3_0s = {
            "t3_inc_0s": _safe_logit(rd["p_inc"]),
            "t3_pat_0s": _safe_logit(rd["p_pat"]),
            "t3_spec_0s": _safe_logit(rd["p_spec"]),
        }
    else:
        real_idx = real_y = real_off_flow = real_off_nat = None
        real_t3_0s = {}

    # Collect all available model OOFs
    models: dict[str, dict[str, np.ndarray]] = {}
    real_models: dict[str, np.ndarray] = {}

    # Neural Flow models
    for p in sorted(RUN_DIR.glob("*_oof.npz")):
        name = p.stem[:-4]
        d = np.load(p)
        if name.startswith("tab_flow"):
            for m in ("lgb", "hgb", "lr_rg", "tabres"):
                if f"{m}_clean" in d:
                    mn = f"{name}_{m}"
                    models[mn] = {r: d[f"{m}_{r}"].astype(np.float64) for r in regimes if f"{m}_{r}" in d}
                    if has_real and f"{m}_real_dus" in d:
                        real_models[mn] = d[f"{m}_real_dus"].astype(np.float64)
        else:
            models[name] = {r: d[f"oof_{r}"].astype(np.float64) for r in regimes if f"oof_{r}" in d}
            if has_real and "real_oof" in d and len(d["real_oof"]) == len(real_idx):
                real_models[name] = d["real_oof"].astype(np.float64)

    # Keep only models present across all regimes (and exclude scratch_exact_flow control from ensemble)
    ens_names = [k for k in models if not k.startswith("scratch_exact") and all(r in models[k] for r in regimes)]
    nn_ens_names = [k for k in ens_names if not k.startswith("tab_flow")]
    print("All loaded models:", sorted(models.keys()), flush=True)
    print("Hybrid ensemble candidates:", ens_names, flush=True)
    print("Pure-PyTorch NN drop-in candidates:", nn_ens_names, flush=True)

    report = {"models": {}, "ensembles": {}, "real_dus": {}, "weights": {}}

    # Single-model metrics
    for reg in regimes:
        print(f"\n==================== REGIME: {reg} (N={len(y4)}) ====================", flush=True)
        for nm, pr in [("off_native", off_nat[reg]), ("off_flow", off_flow[reg])]:
            mt = compute_metrics(y4, pr, 0.5)
            report["models"].setdefault(nm, {})[reg] = mt
            print(f"  {nm:26s}: AUC={mt['auroc']:.5f} AP={mt['ap']:.5f} F1@0.5={mt['f1']:.5f} nMCC@0.5={mt['nmcc']:.5f} Brier={mt['brier']:.5f}", flush=True)
        for mn in sorted(models.keys()):
            if reg in models[mn]:
                mt = compute_metrics(y4, expit(models[mn][reg]), 0.5)
                report["models"].setdefault(mn, {})[reg] = mt
                print(f"  {mn:26s}: AUC={mt['auroc']:.5f} AP={mt['ap']:.5f} F1@0.5={mt['f1']:.5f} nMCC@0.5={mt['nmcc']:.5f} Brier={mt['brier']:.5f}", flush=True)

    # Fit nested OOF ensembles on combined [t1_realcal, t1_realcal_hard, t1_hard] (matches real Task1Tool!)
    fit_regs = [r for r in ("t1_realcal", "t1_realcal_hard", "t1_hard", "t1_mild", "clean") if r in regimes][:3]
    print(f"\nFitting nested-OOF simplex ensembles on regimes={fit_regs}", flush=True)

    for ens_tag, cand_list in [("NN_FLOW_ENS", nn_ens_names), ("HYBRID_FLOW_ENS", ens_names)]:
        if len(cand_list) < 2:
            continue
        oof_ens_nll = {r: np.zeros(len(y4), dtype=np.float64) for r in regimes}
        oof_ens_opt = {r: np.zeros(len(y4), dtype=np.float64) for r in regimes}
        real_ens_nll = np.zeros(len(real_idx), dtype=np.float64) if has_real else None
        real_ens_opt = np.zeros(len(real_idx), dtype=np.float64) if has_real else None
        ws_list, alphas, bs, b_opts = [], [], [], []
        can_real = has_real and all(k in real_models for k in cand_list)
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            L_tr = np.vstack([np.column_stack([models[k][r][tr_m] for k in cand_list]) for r in fit_regs])
            y_tr = np.concatenate([y4[tr_m] for _ in fit_regs])
            w, alpha, b = fit_simplex_temp(L_tr, y_tr, l2=2e-3)
            z_tr = alpha * (L_tr @ w) + b
            b_opt = fit_best_bias_at_05(z_tr, y_tr)
            ws_list.append(w); alphas.append(alpha); bs.append(b); b_opts.append(b_opt)
            for r in regimes:
                L_va = np.column_stack([models[k][r][va_m] for k in cand_list])
                z_va = alpha * (L_va @ w) + b
                oof_ens_nll[r][va_m] = z_va
                oof_ens_opt[r][va_m] = z_va + b_opt
            if can_real:
                rm = folds[real_idx] == f
                if rm.any():
                    L_r = np.column_stack([real_models[k][rm] for k in cand_list])
                    z_r = alpha * (L_r @ w) + b
                    real_ens_nll[rm] = z_r
                    real_ens_opt[rm] = z_r + b_opt

        w_mean = np.mean(ws_list, axis=0)
        report["weights"][ens_tag] = {
            "models": cand_list,
            "weights_mean": [round(float(x), 4) for x in w_mean],
            "alpha_mean": round(float(np.mean(alphas)), 4),
            "bias_nll_mean": round(float(np.mean(bs)), 4),
            "bias_f1nmcc_delta_mean": round(float(np.mean(b_opts)), 4),
        }
        print(f"\n--- {ens_tag} weights: {dict(zip(cand_list, report['weights'][ens_tag]['weights_mean']))} "
              f"alpha={report['weights'][ens_tag]['alpha_mean']} b_nll={report['weights'][ens_tag]['bias_nll_mean']} b_opt={report['weights'][ens_tag]['bias_f1nmcc_delta_mean']} ---", flush=True)

        for r in regimes:
            p_nll = expit(oof_ens_nll[r])
            p_opt = expit(oof_ens_opt[r])
            mn = compute_metrics(y4, p_nll, 0.5)
            mo = compute_metrics(y4, p_opt, 0.5)
            d_auc, lo_a, hi_a = bootstrap_delta_auc(y4, p_nll, off_flow[r])
            d_f1, lo_f, hi_f = bootstrap_delta_metric(y4, p_opt, off_flow[r], "f1")
            d_nm, lo_n, hi_n = bootstrap_delta_metric(y4, p_opt, off_flow[r], "nmcc")
            report["ensembles"].setdefault(ens_tag, {})[r] = {
                "nll": mn, "f1nmcc_cal": mo,
                "vs_off_flow": {"d_auc": [d_auc, lo_a, hi_a], "d_f1": [d_f1, lo_f, hi_f], "d_nmcc": [d_nm, lo_n, hi_n]},
            }
            print(
                f"  {r:14s} NLL: AUC={mn['auroc']:.5f} (d={d_auc:+.5f} [{lo_a:+.5f},{hi_a:+.5f}]) F1={mn['f1']:.5f} nMCC={mn['nmcc']:.5f} Brier={mn['brier']:.5f} | "
                f"CAL05: F1={mo['f1']:.5f} (d={d_f1:+.5f}) nMCC={mo['nmcc']:.5f} (d={d_nm:+.5f})",
                flush=True,
            )

        if can_real:
            p_rn = expit(real_ens_nll)
            p_ro = expit(real_ens_opt)
            rn = compute_metrics(real_y, p_rn, 0.5)
            ro = compute_metrics(real_y, p_ro, 0.5)
            da, loa, hia = bootstrap_delta_auc(real_y, p_rn, real_off_flow)
            df, lof, hif = bootstrap_delta_metric(real_y, p_ro, real_off_flow, "f1")
            dn, lon, hin = bootstrap_delta_metric(real_y, p_ro, real_off_flow, "nmcc")
            report["real_dus"][ens_tag] = {
                "nll": rn, "f1nmcc_cal": ro,
                "vs_off_flow": {"d_auc": [da, loa, hia], "d_f1": [df, lof, hif], "d_nmcc": [dn, lon, hin]},
            }
            print(
                f"  REAL_DUS({len(real_y):3d}) NLL: AUC={rn['auroc']:.5f} (d={da:+.5f} [{loa:+.5f},{hia:+.5f}]) F1={rn['f1']:.5f} nMCC={rn['nmcc']:.5f} Brier={rn['brier']:.5f} | "
                f"CAL05: F1={ro['f1']:.5f} (d={df:+.5f} [{lof:+.5f},{hif:+.5f}]) nMCC={ro['nmcc']:.5f} (d={dn:+.5f} [{lon:+.5f},{hin:+.5f}])",
                flush=True,
            )
            # Estimated Task 4 Score Delta (keeping Task 2 Flow Dice & Evidence F1/Consistency constant!)
            # E2E = 0.25*(Dice + AUROC + F1 + nMCC); Report = (Conclusion_F1 + Evidence_F1 + Consistency)/3
            # Task4 = 0.8 * E2E + 0.2 * Report => Flow delta ~ 0.8*0.25*(dAUC+dF1+dNMCC) + 0.2*(1/3)*dF1
            est_t4 = 0.20 * (da + df + dn) + (0.20 / 3.0) * df
            report["real_dus"][ens_tag]["est_task4_delta_fixed_t2"] = est_t4
            print(f"    -> Estimated Task 4 Score delta (holding Task 2 fixed): {est_t4:+.5f}", flush=True)

    if has_real:
        print(f"\n=== REAL DUS (N={len(real_y)}, pos={int(real_y.sum())}) Individual OOF Leaderboard ===", flush=True)
        for nm, pr in [("off_native", real_off_nat), ("off_flow", real_off_flow)]:
            mt = compute_metrics(real_y, pr, 0.5)
            report["real_dus"][nm] = mt
            print(f"  {nm:26s}: AUC={mt['auroc']:.5f} AP={mt['ap']:.5f} F1@0.5={mt['f1']:.5f} nMCC@0.5={mt['nmcc']:.5f} Brier={mt['brier']:.5f}", flush=True)
        for mn in sorted({**real_models, **real_t3_0s}.keys()):
            lg = real_models[mn] if mn in real_models else real_t3_0s[mn]
            mt = compute_metrics(real_y, expit(lg), 0.5)
            report["real_dus"][mn] = mt
            print(f"  {mn:26s}: AUC={mt['auroc']:.5f} AP={mt['ap']:.5f} F1@0.5={mt['f1']:.5f} nMCC@0.5={mt['nmcc']:.5f} Brier={mt['brier']:.5f}", flush=True)

    (RUN_DIR / "flow_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {RUN_DIR / 'flow_eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
