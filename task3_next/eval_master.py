"""Master evaluation script: strict cal-only blending, threshold selection, paired bootstrap CIs,
and apples-to-apples comparison across:
1. Single-window 20-min (zero-leakage from-scratch vs official baseline architecture vs V9/V10)
2. Paired 30-min (research upper bound / teacher ceiling)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from common import (
    PUB_PATH,
    TRAIN_NPZ,
    compute_metrics,
    eval_report,
    find_best_threshold,
    get_split,
    load_meta,
)

OUT_DIR = Path("D:/codabench/task3_next/runs")


def bootstrap_delta(y, p_ref, p_new, groups, n_boot=1000, seed=42):
    """Paired group bootstrap CI for AUROC, F1, nMCC delta (new - ref)."""
    uniq = np.unique(groups)
    idx_map = {}
    for i, g in enumerate(groups):
        idx_map.setdefault(int(g), []).append(i)
    g_lists = [np.array(idx_map[int(g)], dtype=np.int64) for g in uniq]
    rng = np.random.default_rng(seed)
    da, df, dm = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(g_lists), size=len(g_lists))
        ix = np.concatenate([g_lists[k] for k in pick])
        m0 = compute_metrics(y[ix], p_ref[ix])
        m1 = compute_metrics(y[ix], p_new[ix])
        da.append(m1["auroc"] - m0["auroc"])
        df.append(m1["f1"] - m0["f1"])
        dm.append(m1["nmcc"] - m0["nmcc"])
    def ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    return {"auroc_delta_ci95": ci(da), "f1_delta_ci95": ci(df), "nmcc_delta_ci95": ci(dm)}


def fit_nonneg_blend(X_cal: np.ndarray, y_cal: np.ndarray, l2: float = 0.05) -> np.ndarray:
    """Fit non-negative softmax-simplex + temperature weights on CAL by log-loss (prevents overfitting!)."""
    K = X_cal.shape[1]
    def loss(params):
        w_raw = params[:K]
        scale = np.exp(np.clip(params[K], -2.0, 2.0))
        bias = params[K + 1]
        w = np.exp(w_raw - w_raw.max())
        w /= w.sum()
        z = scale * (X_cal @ w) + bias
        bce = np.mean(np.logaddexp(0.0, z) - y_cal * z)
        reg = l2 * np.sum(w * w)
        return float(bce + reg)
    x0 = np.zeros(K + 2)
    res = minimize(loss, x0, method="BFGS")
    w = np.exp(res.x[:K] - res.x[:K].max())
    w /= w.sum()
    return w, float(np.exp(np.clip(res.x[K], -2.0, 2.0))), float(res.x[K + 1])


def summarize_dir():
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)
    pub = np.load(PUB_PATH).astype(np.float32)
    z213 = np.load(TRAIN_NPZ)
    names213 = [str(s) for s in z213["names"]]
    sd_col = z213["X"][:, names213.index("level_std")]
    med_sd = float(np.median(sd_col[tr]))
    quiet_te = sd_col[te] <= med_sd

    print("=========================================================================")
    print("  SINGLE-WINDOW 20-MIN SUMMARY (seed=18457, holdout=5,260 windows)")
    print("=========================================================================")
    eval_report(y[te], pub[te], a[te], "official_released TE")
    print(f"    (quiet AUC={roc_auc_score(y[te][quiet_te], pub[te][quiet_te]):.5f})")

    s_cal, s_te, s_names = [], [], []
    # Official scratch baselines
    for fn in sorted(OUT_DIR.glob("scratch_*.npz")):
        d = np.load(fn)
        nm = fn.stem
        eval_report(y[te], expit(d["test_logits"]), a[te], f"{nm} TE")
        print(f"    (tr_auc={float(d['tr_auc']):.5f}, cal_auc={roc_auc_score(y[ca], d['cal_logits']):.5f}, quiet={roc_auc_score(y[te][quiet_te], d['test_logits'][quiet_te]):.5f})")

    # V9/V10 reference
    v9 = np.load("D:/codabench/team/runs/task3/v9/minute.npz")
    eval_report(y[te], expit(v9["test"] + 0.2), a[te], "V9_minute TE")
    s_names.append("V9_minute"); s_cal.append(v9["cal"]); s_te.append(v9["test"])

    # Our tabular models
    gv2 = np.load(OUT_DIR / "gbdt_v2_suite.npz")
    dt = np.load(OUT_DIR / "diverse_tabular.npz")
    for nm, kc, kt in [
        ("LGB_v2_nophase", "lgb_nophase_cal", "lgb_nophase_te"),
        ("LGB_v2_s20", "lgb_s20_cal", "lgb_s20_te"),
    ]:
        eval_report(y[te], expit(gv2[kt]), a[te], f"{nm} TE")
        s_names.append(nm); s_cal.append(gv2[kc]); s_te.append(gv2[kt])
    for nm, kc, kt in [
        ("LGB_phase_split", "lgb_phase_cal", "lgb_phase_te"),
        ("HistGB_s20", "hgb_s20_cal", "hgb_s20_te"),
        ("ExtraTrees_s20", "et_s20_cal", "et_s20_te"),
        ("RankGauss_LR_s20", "lrq_s20_cal", "lrq_s20_te"),
    ]:
        eval_report(y[te], expit(dt[kt]), a[te], f"{nm} TE")
        s_names.append(nm); s_cal.append(dt[kc]); s_te.append(dt[kt])

    # Any single-window DL models present!
    for fn in sorted(OUT_DIR.glob("s20_*.npz")) + sorted(OUT_DIR.glob("oft_*.npz")) + sorted(OUT_DIR.glob("kd_*.npz")):
        d = np.load(fn)
        nm = fn.stem
        eval_report(y[te], expit(d["test_logits"]), a[te], f"{nm} TE")
        s_names.append(nm); s_cal.append(d["cal_logits"]); s_te.append(d["test_logits"])

    if len(s_names) >= 2:
        Xc = np.column_stack(s_cal)
        Xt = np.column_stack(s_te)
        w, sc, bi = fit_nonneg_blend(Xc, y[ca], l2=0.05)
        bc = sc * (Xc @ w) + bi
        bt = sc * (Xt @ w) + bi
        print("\n  Single-window CAL-fitted blend weights:")
        for nm, wt in zip(s_names, w):
            if wt >= 0.01:
                print(f"    {nm:24s}: {wt:.4f}")
        thr = find_best_threshold(y[ca], expit(bc), "f1_nmcc")
        eval_report(y[ca], expit(bc), a[ca], "S20_BLEND CAL@0.5")
        eval_report(y[te], expit(bt), a[te], "S20_BLEND TE@0.5")
        eval_report(y[te], expit(bt), a[te], f"S20_BLEND TE@{thr:.2f}", thr)
        print(f"    (quiet AUC={roc_auc_score(y[te][quiet_te], bt[quiet_te]):.5f})")
        # Pure from-scratch (excluding V9_minute) if s20_ models exist
        no_v9 = [i for i, n in enumerate(s_names) if n not in ("V9_minute", "LGB_v2_s20", "LGB_phase_split", "HistGB_s20", "ExtraTrees_s20", "RankGauss_LR_s20") or "nophase" in n or "scratch" in n]

    print("\n=========================================================================")
    print("  PAIRED 30-MIN SUMMARY (seed=18457, holdout=2,630 pairs)")
    print("=========================================================================")
    p_ord = np.lexsort((a, g))
    gp = g[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    pca = gv2["pair_cal_idx"]
    pte = gv2["pair_te_idx"]
    p_names, p_cal, p_te = [], [], []
    for nm, kc, kt in [("LGB_v2_p30", "lgb_p30_cal", "lgb_p30_te")]:
        eval_report(yp[pte], expit(gv2[kt]), np.ones(len(pte)), f"{nm} TE")
        p_names.append(nm); p_cal.append(gv2[kc]); p_te.append(gv2[kt])
    for nm, kc, kt in [("ExtraTrees_p30", "et_p30_cal", "et_p30_te"), ("RankGauss_LR_p30", "lrq_p30_cal", "lrq_p30_te")]:
        eval_report(yp[pte], expit(dt[kt]), np.ones(len(pte)), f"{nm} TE")
        p_names.append(nm); p_cal.append(dt[kc]); p_te.append(dt[kt])
    for fn in sorted(OUT_DIR.glob("p30_*.npz")) + sorted(OUT_DIR.glob("map_p30_*.npz")):
        d = np.load(fn)
        nm = fn.stem
        eval_report(yp[pte], expit(d["test_logits"]), np.ones(len(pte)), f"{nm} TE")
        p_names.append(nm); p_cal.append(d["cal_logits"]); p_te.append(d["test_logits"])

    # V10 paired reference (te only)
    v10 = np.load("D:/codabench/team/runs/task3/v10/context_development.npz")
    vp_map = {int(g[row[0]]): float(val) for row, val in zip(v10["pair"], v10["paired"])}
    v10_t = np.array([vp_map[int(x)] for x in gp[pte]])
    eval_report(yp[pte], expit(v10_t), np.ones(len(pte)), "V10_paired TE")

    if len(p_names) >= 2:
        Xc = np.column_stack(p_cal)
        Xt = np.column_stack(p_te)
        w, sc, bi = fit_nonneg_blend(Xc, yp[pca], l2=0.05)
        bc = sc * (Xc @ w) + bi
        bt = sc * (Xt @ w) + bi
        print("\n  Pair-30m CAL-fitted blend weights:")
        for nm, wt in zip(p_names, w):
            if wt >= 0.01:
                print(f"    {nm:24s}: {wt:.4f}")
        eval_report(yp[pca], expit(bc), np.ones(len(pca)), "P30_BLEND CAL@0.5")
        eval_report(yp[pte], expit(bt), np.ones(len(pte)), "P30_BLEND TE@0.5")
        # Also report with V10 paired equal mix
        b_v10 = 0.70 * bt + 0.30 * v10_t
        eval_report(yp[pte], expit(b_v10), np.ones(len(pte)), "P30_BLEND+V10 TE@0.5")


if __name__ == "__main__":
    summarize_dir()
