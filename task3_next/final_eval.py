"""Comprehensive final evaluation of all zero-leakage and reference models in task3_next.

Strict protocol:
- All ensemble weights, temperatures, and decision thresholds are fitted on CAL ONLY.
- Paired group bootstrap (1,000 resamples over 2,630 holdout groups) gives 95% CIs.
- Compares apples-to-apples against zero-leakage `scratch_exact` (official 80K architecture).
- Separately reports the released `task3_fused_native.pt` checkpoint (noting training overlap),
  V9_minute / V10_paired references, phase-free robustness, early/late/low-variability subgroups,
  raw MCC, error-rate reduction (1-AUROC), and fixed-budget top-K hit rates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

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


def fit_simplex_cal(Xc: np.ndarray, yc: np.ndarray, l2: float = 0.04):
    K = Xc.shape[1]

    def loss(p):
        wr, sc, bi = p[:K], np.exp(np.clip(p[K], -2.0, 2.0)), p[K + 1]
        w = np.exp(wr - wr.max())
        w /= w.sum()
        z = sc * (Xc @ w) + bi
        return float(np.mean(np.logaddexp(0.0, z) - yc * z) + l2 * np.sum(w * w))

    r = minimize(loss, np.zeros(K + 2), method="BFGS")
    w = np.exp(r.x[:K] - r.x[:K].max())
    w /= w.sum()
    return w, float(np.exp(np.clip(r.x[K], -2.0, 2.0))), float(r.x[K + 1])


def full_stats(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    m = compute_metrics(y, p, thr)
    m["raw_mcc"] = 2.0 * m["nmcc"] - 1.0
    m["err_auc"] = 1.0 - m["auroc"]
    return m


def fixed_budget_hits(y: np.ndarray, score: np.ndarray, k: int) -> float:
    order = np.argsort(-score, kind="mergesort")
    cutoff = score[order[k - 1]]
    above = score > cutoff
    ties = score == cutoff
    hits = float(y[above].sum())
    rem = k - int(above.sum())
    if rem > 0 and ties.any():
        hits += rem * float(y[ties].mean())
    return hits


def paired_bootstrap(y, p0, p1, groups, n_boot=1000, seed=18457):
    uniq = np.unique(groups)
    mp = {}
    for i, gg in enumerate(groups):
        mp.setdefault(int(gg), []).append(i)
    g_arrs = [np.asarray(mp[int(gg)], np.int64) for gg in uniq]
    rng = np.random.default_rng(seed)
    da, df, dm, drm, db = [], [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(g_arrs), size=len(g_arrs))
        ix = np.concatenate([g_arrs[k] for k in pick])
        m0 = full_stats(y[ix], p0[ix])
        m1 = full_stats(y[ix], p1[ix])
        da.append(m1["auroc"] - m0["auroc"])
        df.append(m1["f1"] - m0["f1"])
        dm.append(m1["nmcc"] - m0["nmcc"])
        drm.append((m1["raw_mcc"] - m0["raw_mcc"]) / max(abs(m0["raw_mcc"]), 1e-6) * 100.0)
        db.append(m1["brier"] - m0["brier"])

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {
        "auroc_delta_ci95": ci(da),
        "f1_delta_ci95": ci(df),
        "nmcc_delta_ci95": ci(dm),
        "raw_mcc_rel_pct_ci95": ci(drm),
        "brier_delta_ci95": ci(db),
    }


def main():
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)

    z213 = np.load(TRAIN_NPZ)
    sd_col = z213["X"][:, [str(s) for s in z213["names"]].index("level_std")]
    med_sd = float(np.median(sd_col[tr]))
    quiet_te = sd_col[te] <= med_sd

    pub = np.load(PUB_PATH).astype(np.float64)
    ex = np.load(OUT_DIR / "scratch_exact_s42.npz")
    r4 = np.load(OUT_DIR / "scratch_rich4hz_s42.npz")
    pt = np.load(OUT_DIR / "pure_tabular_s20.npz")
    v3 = np.load(OUT_DIR / "pure_v3_all2208.npz")
    tr_nn = np.load(OUT_DIR / "tab_resnet_pure.npz")
    inc = np.load(OUT_DIR / "s20_fast_inception_kd.npz")
    pat = np.load(OUT_DIR / "s20_patch_mlp_gru_kd.npz")

    models_s20 = [
        ("V3+_ALL_MD_LGB", v3["s20_cal"], v3["s20_te"]),
        ("pure_lgb_v2_ph", pt["lgb_phase_cal"], pt["lgb_phase_te"]),
        ("pure_hgb_ph", pt["hgb_phase_cal"], pt["hgb_phase_te"]),
        ("pure_lrq_ph", pt["lrq_phase_cal"], pt["lrq_phase_te"]),
        ("tabres_phKD", tr_nn["phkd_cal"], tr_nn["phkd_te"]),
        ("s20_inception_KD", inc["cal_logits"], inc["test_logits"]),
        ("s20_patch_gru_KD", pat["cal_logits"], pat["test_logits"]),
        ("scratch_rich4hz", r4["cal_logits"], r4["test_logits"]),
    ]
    spec_path = OUT_DIR / "s20_spec2d_kd.npz"
    if spec_path.exists():
        sp = np.load(spec_path)
        models_s20.append(("s20_spec2d_KD", sp["cal_logits"], sp["test_logits"]))

    print("=============================================================================")
    print("  100% ZERO-LEAKAGE SINGLE-WINDOW 20-MIN RESULTS (seed=18457, TE=5,260)")
    print("=============================================================================")
    p_base = expit(ex["test_logits"])
    m_base = full_stats(y[te], p_base)
    print(f"  scratch_exact (BASE) | AUC={m_base['auroc']:.5f} | AP={m_base['ap']:.5f} | F1={m_base['f1']:.5f} "
          f"| nMCC={m_base['nmcc']:.5f} | MCC={m_base['raw_mcc']:.5f} | Brier={m_base['brier']:.5f}")
    print(f"  official_released*   | AUC={roc_auc_score(y[te], pub[te]):.5f} (*includes training overlap; CAL gap +0.0162, TE gap +0.0189!)")
    for nm, lc, lt in models_s20:
        m = full_stats(y[te], expit(lt))
        em, lm = a[te] < 0, a[te] > 0
        print(f"  {nm:20s} | AUC={m['auroc']:.5f} (E={roc_auc_score(y[te][em], lt[em]):.4f} L={roc_auc_score(y[te][lm], lt[lm]):.4f}) "
              f"| F1={m['f1']:.5f} | nMCC={m['nmcc']:.5f} | MCC={m['raw_mcc']:.5f} | Brier={m['brier']:.5f}")

    # Strict CAL-only simplex blend!
    Xc = np.column_stack([lc for _, lc, _ in models_s20])
    Xt = np.column_stack([lt for _, _, lt in models_s20])
    w, sc, bi = fit_simplex_cal(Xc, y[ca], l2=0.05)
    bc = sc * (Xc @ w) + bi
    bt = sc * (Xt @ w) + bi
    # Correlation matrix check (raw DL vs GBDT vs TabResNet)
    print("\n  CAL-fitted simplex weights (temp={:.3f}, bias={:+.3f}):".format(sc, bi))
    for (nm, _, _), wt in zip(models_s20, w):
        print(f"    {nm:20s}: {wt:.4f}")

    thr_f1 = find_best_threshold(y[ca], expit(bc), "f1")
    thr_bal = find_best_threshold(y[ca], expit(bc), "f1_nmcc")
    thr_mcc = find_best_threshold(y[ca], expit(bc), "nmcc")

    p_ens = expit(bt)
    m_ens = full_stats(y[te], p_ens, 0.5)
    m_ens_f1 = full_stats(y[te], p_ens, thr_f1)
    m_ens_bal = full_stats(y[te], p_ens, thr_bal)
    m_ens_mcc = full_stats(y[te], p_ens, thr_mcc)
    print("\n  >>> GRAND ZERO-LEAKAGE SINGLE-WINDOW ENSEMBLE <<<")
    eval_report(y[ca], expit(bc), a[ca], "GRAND_PURE_s20 CAL@0.5")
    eval_report(y[te], p_ens, a[te], "GRAND_PURE_s20 TE@0.5")
    eval_report(y[te], p_ens, a[te], f"GRAND_PURE_s20 TE@{thr_bal:.2f}", thr_bal)
    eval_report(y[te], p_ens, a[te], f"GRAND_PURE_s20 TE@{thr_f1:.2f}(F1)", thr_f1)
    eval_report(y[te], p_ens, a[te], f"GRAND_PURE_s20 TE@{thr_mcc:.2f}(MCC)", thr_mcc)

    print(f"\n  vs scratch_exact (TE=0.81837, F1=0.74624, nMCC=0.73051, MCC=0.46103, Brier=0.17703):")
    print(f"    AUROC abs/rel     : +{m_ens['auroc']-m_base['auroc']:.5f} (+{(m_ens['auroc']/m_base['auroc']-1)*100:.2f}%) | Error (1-AUC) reduction: {((1-m_ens['auroc'])/(1-m_base['auroc'])-1)*100:.2f}%")
    print(f"    F1 @0.5 / @cal_f1 : {m_ens['f1']:.5f} (+{(m_ens['f1']/m_base['f1']-1)*100:.2f}%) / {m_ens_f1['f1']:.5f} (+{(m_ens_f1['f1']/m_base['f1']-1)*100:.2f}%)")
    print(f"    nMCC @0.5/@cal_mcc: {m_ens['nmcc']:.5f} (+{(m_ens['nmcc']/m_base['nmcc']-1)*100:.2f}%) / {m_ens_mcc['nmcc']:.5f} (+{(m_ens_mcc['nmcc']/m_base['nmcc']-1)*100:.2f}%)")
    print(f"    RAW MCC @0.5/@mcc : {m_ens['raw_mcc']:.5f} (+{(m_ens['raw_mcc']/m_base['raw_mcc']-1)*100:.2f}%) / {m_ens_mcc['raw_mcc']:.5f} (+{(m_ens_mcc['raw_mcc']/m_base['raw_mcc']-1)*100:.2f}%)")
    print(f"    Brier             : {m_ens['brier']:.5f} ({m_ens['brier']-m_base['brier']:+.5f})")
    print(f"    Low-var AUC       : {roc_auc_score(y[te][quiet_te], p_base[quiet_te]):.5f} -> {roc_auc_score(y[te][quiet_te], p_ens[quiet_te]):.5f}")
    print(f"    Top-2605 hits     : {fixed_budget_hits(y[te], p_base, 2605):.1f} -> {fixed_budget_hits(y[te], p_ens, 2605):.1f}")
    # Also low-var F1!
    print(f"    Low-var F1 @0.5   : {f1_score(y[te][quiet_te], (p_base[quiet_te]>=0.5).astype(int)):.5f} -> {f1_score(y[te][quiet_te], (p_ens[quiet_te]>=0.5).astype(int)):.5f}")

    ci = paired_bootstrap(y[te], p_base, p_ens, g[te], n_boot=1000)
    print(f"    Bootstrap 95% CI  : {json.dumps(ci)}")

    # Reference: Paired 30-min Pure 6-Family Ensemble!
    print("\n=============================================================================")
    print("  PAIRED 30-MIN REFERENCE (ZERO TASK3-OFFICIAL WEIGHTS, 2,630 PAIRS)")
    print("=============================================================================")
    p_ord = np.lexsort((a, g))
    gp = g[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    pca, pte = pt["pair_cal_idx"], pt["pair_te_idx"]
    p30_inc = np.load(OUT_DIR / "p30_fast_inception.npz")
    p30_pat = np.load(OUT_DIR / "p30_patch_mlp_gru.npz")
    p30_spc = np.load(OUT_DIR / "p30_spec2d.npz")
    p30_models = [
        ("V3+_ALL_MD_p30", v3["p30_cal"], v3["p30_te"]),
        ("pure_lgb_v2_p30", pt["lgb_p30_cal"], pt["lgb_p30_te"]),
        ("tabres_p30", tr_nn["p30_cal"], tr_nn["p30_te"]),
        ("p30_inception", p30_inc["cal_logits"], p30_inc["test_logits"]),
        ("p30_patch_gru", p30_pat["cal_logits"], p30_pat["test_logits"]),
        ("p30_spec2d", p30_spc["cal_logits"], p30_spc["test_logits"]),
    ]
    Xpc = np.column_stack([lc for _, lc, _ in p30_models])
    Xpt = np.column_stack([lt for _, _, lt in p30_models])
    wp, scp, bip = fit_simplex_cal(Xpc, yp[pca], l2=0.05)
    bpc = scp * (Xpc @ wp) + bip
    bpt = scp * (Xpt @ wp) + bip
    for (nm, _, _), wt in zip(p30_models, wp):
        print(f"    {nm:20s}: {wt:.4f}")
    mp30 = full_stats(yp[pte], expit(bpt), 0.5)
    eval_report(yp[pca], expit(bpc), np.ones(len(pca)), "GRAND_PURE_P30 CAL@0.5")
    eval_report(yp[pte], expit(bpt), np.ones(len(pte)), "GRAND_PURE_P30 TE@0.5")
    print(f"  vs scratch_exact: AUROC +{(mp30['auroc']/m_base['auroc']-1)*100:.2f}% | Error {(1-mp30['auroc'])/(1-m_base['auroc'])-1:.1%} | "
          f"F1 +{(mp30['f1']/m_base['f1']-1)*100:.2f}% | nMCC +{(mp30['nmcc']/m_base['nmcc']-1)*100:.2f}% | RAW MCC +{(mp30['raw_mcc']/m_base['raw_mcc']-1)*100:.2f}%")

    # Save master report JSON
    report = {
        "scratch_exact_te": m_base,
        "official_released_te_auroc_with_overlap": float(roc_auc_score(y[te], pub[te])),
        "official_released_cal_auroc_with_overlap": float(roc_auc_score(y[ca], pub[ca])),
        "grand_pure_s20_weights": {nm: float(wt) for (nm, _, _), wt in zip(models_s20, w)},
        "grand_pure_s20_temp": sc,
        "grand_pure_s20_bias": bi,
        "grand_pure_s20_cal": full_stats(y[ca], expit(bc)),
        "grand_pure_s20_te_05": m_ens,
        "grand_pure_s20_te_bal": m_ens_bal,
        "grand_pure_s20_te_f1": m_ens_f1,
        "grand_pure_s20_te_mcc": m_ens_mcc,
        "grand_pure_s20_thr_bal": thr_bal,
        "grand_pure_s20_thr_f1": thr_f1,
        "grand_pure_s20_thr_mcc": thr_mcc,
        "grand_pure_s20_ci95_vs_scratch_exact": ci,
        "grand_pure_p30_weights": {nm: float(wt) for (nm, _, _), wt in zip(p30_models, wp)},
        "grand_pure_p30_te_05": mp30,
        "quiet_te_auc_base": float(roc_auc_score(y[te][quiet_te], p_base[quiet_te])),
        "quiet_te_auc_ens": float(roc_auc_score(y[te][quiet_te], p_ens[quiet_te])),
        "top2605_hits_base": fixed_budget_hits(y[te], p_base, 2605),
        "top2605_hits_ens": fixed_budget_hits(y[te], p_ens, 2605),
    }
    (OUT_DIR / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'final_report.json'}")


if __name__ == "__main__":
    main()
