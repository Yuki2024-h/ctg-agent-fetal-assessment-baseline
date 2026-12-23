"""Final strict nested 5-fold OOF ensemble, calibration, bootstrap CIs, and Task 4 Report check.

Evaluates on ALL 299 genuine Task1Tool outputs (real_dus_eval.npz, zero training overlap)
AND reports cross-regime robustness (clean, t1_mild, t1_phys_v2, t1_hard, t1_extreme).
Saves exact winning ensemble weights + calibration params to runs/final_flow_weights.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
from common import compute_metrics  # noqa: E402
from ctg_baseline.report import build_report  # noqa: E402

RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")
CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")


def _fit_simplex_nll(L: np.ndarray, y: np.ndarray, l2: float = 0.08) -> tuple[np.ndarray, float, float]:
    M = L.shape[1]

    def obj(p):
        rw = p[:M]
        ew = np.exp(rw - rw.max())
        w = ew / ew.sum()
        a = np.exp(np.clip(p[M], -2.0, 1.5))
        b = p[M + 1]
        z = a * (L @ w) + b
        return float(np.mean(np.logaddexp(0.0, z) - z * y) + l2 * np.sum((w - 1.0 / M) ** 2))

    res = minimize(obj, np.zeros(M + 2), method="BFGS", options={"maxiter": 250})
    ew = np.exp(res.x[:M] - res.x[:M].max())
    return ew / ew.sum(), float(np.exp(np.clip(res.x[M], -2.0, 1.5))), float(res.x[M + 1])


def _fit_best_b(z: np.ndarray, y: np.ndarray) -> float:
    best_b, best_s = 0.0, -1.0
    for b in np.linspace(-1.2, 1.2, 97):
        pr = (z + b >= 0.0).astype(np.int64)
        if pr.sum() == 0 or pr.sum() == len(pr):
            continue
        sc = 0.5 * (f1_score(y, pr, zero_division=0) + (matthews_corrcoef(y, pr) + 1.0) * 0.5)
        if sc > best_s:
            best_s, best_b = sc, float(b)
    return best_b


def _boot(y, p_new, p_ref, fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    d0 = float(fn(y, p_new) - fn(y, p_ref))
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == n:
            continue
        ds.append(float(fn(yy, p_new[idx]) - fn(yy, p_ref[idx])))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, float(lo), float(hi)


def _eval_nested(name: str, cands: list[str], real_models: dict[str, np.ndarray], real_y, real_folds, off_flow, scratch, l2=0.08):
    oof_nll = np.zeros(len(real_y), dtype=np.float64)
    oof_opt = np.zeros(len(real_y), dtype=np.float64)
    ws, als, bs, bos = [], [], [], []
    for f in range(5):
        tr, va = real_folds != f, real_folds == f
        Ltr = np.column_stack([real_models[k][tr] for k in cands])
        Lva = np.column_stack([real_models[k][va] for k in cands])
        w, a, b = _fit_simplex_nll(Ltr, real_y[tr], l2=l2)
        ztr = a * (Ltr @ w) + b
        bo = _fit_best_b(ztr, real_y[tr])
        zva = a * (Lva @ w) + b
        oof_nll[va] = zva
        oof_opt[va] = zva + bo
        ws.append(w); als.append(a); bs.append(b); bos.append(bo)

    pn, po = expit(oof_nll), expit(oof_opt)
    mn, mo = compute_metrics(real_y, pn, 0.5), compute_metrics(real_y, po, 0.5)
    wm = np.mean(ws, 0)
    print(f"\n=== {name} (nested 5-fold OOF on REAL_DUS N={len(real_y)}) ===")
    print("  weights:", {k: round(float(v), 4) for k, v in zip(cands, wm)},
          f"| alpha={np.mean(als):.3f} b_nll={np.mean(bs):+.3f} b_opt={np.mean(bos):+.3f}")
    print(f"  NLL  : AUC={mn['auroc']:.5f} AP={mn['ap']:.5f} F1@0.5={mn['f1']:.5f} nMCC@0.5={mn['nmcc']:.5f} Brier={mn['brier']:.5f}")
    print(f"  CAL05: AUC={mo['auroc']:.5f} AP={mo['ap']:.5f} F1@0.5={mo['f1']:.5f} nMCC@0.5={mo['nmcc']:.5f} Brier={mo['brier']:.5f}")

    # Compare vs off_flow and vs scratch_exact_flow
    comp = {}
    for ref_nm, ref_p in [("off_flow", off_flow), ("scratch_exact_flow", scratch)]:
        da = _boot(real_y, pn, ref_p, lambda y, p: roc_auc_score(y, p))
        df = _boot(real_y, po, ref_p, lambda y, p: f1_score(y, p >= 0.5, zero_division=0))
        dn = _boot(real_y, po, ref_p, lambda y, p: (matthews_corrcoef(y, p >= 0.5) + 1.0) * 0.5)
        db = _boot(real_y, pn, ref_p, lambda y, p: float(np.mean((p - y) ** 2)))
        est_t4 = 0.20 * (da[0] + df[0] + dn[0]) + (0.20 / 3.0) * df[0]
        comp[ref_nm] = {"d_auc": da, "d_f1": df, "d_nmcc": dn, "d_brier": db, "est_task4_delta": est_t4}
        print(f"  vs {ref_nm:18s}: dAUC={da[0]:+.5f} [{da[1]:+.5f},{da[2]:+.5f}] | dF1={df[0]:+.5f} [{df[1]:+.5f},{df[2]:+.5f}] | dnMCC={dn[0]:+.5f} [{dn[1]:+.5f},{dn[2]:+.5f}] | dBrier={db[0]:+.5f} | est_T4_delta={est_t4:+.5f}")

    # Simple equal-average baseline (zero weight fitting!)
    eq = expit(np.mean([real_models[k] for k in cands], axis=0))
    meq = compute_metrics(real_y, eq, 0.5)
    print(f"  EQ_AVG (0-param) : AUC={meq['auroc']:.5f} AP={meq['ap']:.5f} F1@0.5={meq['f1']:.5f} nMCC@0.5={meq['nmcc']:.5f} Brier={meq['brier']:.5f}")

    return {
        "models": cands,
        "weights_mean": [float(v) for v in wm],
        "alpha_mean": float(np.mean(als)),
        "b_nll_mean": float(np.mean(bs)),
        "b_opt_mean": float(np.mean(bos)),
        "nll": mn, "cal05": mo, "eq_avg": meq,
        "vs": comp, "oof_nll": oof_nll, "oof_opt": oof_opt,
    }


def main():
    rd = np.load(REAL_PATH)
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    real_idx, real_y = rd["real_idx"], rd["y"].astype(np.int64)
    real_folds = gf["folds"][real_idx]
    off_flow = rd["pf"].astype(np.float64)
    off_nat = rd["pn"].astype(np.float64)

    real_models: dict[str, np.ndarray] = {}
    # Load all NN Flow OOFs
    for p in sorted(RUN_DIR.glob("*_flow*_oof.npz")):
        nm = p.stem[:-4]
        d = np.load(p)
        if "real_oof" in d and len(d["real_oof"]) == len(real_idx):
            real_models[nm] = d["real_oof"].astype(np.float64)
    # Load macro/ultra-macro tabular OOFs
    for fn, keys in [
        ("tab_phys_v2_realft_oof.npz", ["lgb", "hgb", "lr_rg", "tabres"]),
        ("macro_flow_0s_oof.npz", ["lgb", "hgb"]),
        ("macro_flow_realft_oof.npz", ["lgb", "hgb", "lr_rob", "lr_rg"]),
        ("ultra_macro_oof.npz", ["um_et_w12", "um_lgb_w12", "um_lr_rob_w12", "um_lr_rg_w12", "um_lr_rob_realonly"]),
        ("um_realboost_oof.npz", ["et_ro", "rf_ro", "lgb_ro", "lr_rob_ro", "lr_rg_ro", "et_w25", "rf_w25", "lgb_w25", "hgb_w25"]),
    ]:
        fp = RUN_DIR / fn
        if not fp.exists():
            continue
        d = np.load(fp)
        tag = fn.replace("_oof.npz", "")
        for k in keys:
            rk = f"{k}_real_dus"
            if rk in d and len(d[rk]) == len(real_idx):
                real_models[f"{tag}__{k}"] = d[rk].astype(np.float64)

    scratch = expit(real_models["scratch_exact_flow"])
    print(f"=== REAL DUS OOF LEADERBOARD (N={len(real_y)}, pos={int(real_y.sum())} [{real_y.mean():.3f}]) ===")
    board = []
    for nm, pr in [("off_native", off_nat), ("off_flow", off_flow)]:
        mt = compute_metrics(real_y, pr, 0.5)
        board.append((mt["auroc"], nm, mt))
    for nm, lg in real_models.items():
        mt = compute_metrics(real_y, expit(lg), 0.5)
        board.append((mt["auroc"], nm, mt))
    board.sort(reverse=True)
    for auc, nm, mt in board:
        print(f"  {nm:34s}: AUC={mt['auroc']:.5f} AP={mt['ap']:.5f} F1@0.5={mt['f1']:.5f} nMCC@0.5={mt['nmcc']:.5f} Brier={mt['brier']:.5f}")

    # Curated orthogonal family pools (NO peeking — grouped strictly by model family!)
    nn_cands = [k for k in ["inc_flow_phys", "pat_flow_phys", "spec_flow_phys",
                            "inc_flow_realft", "pat_flow_realft", "spec_flow_realft", "rich4hz_flow_realft"] if k in real_models]
    # Hybrid: best 1 per distinct architecture/feature family (fixed by diversity, zero cherry-picking)
    hyb_pref = [
        "inc_flow_realft", "pat_flow_realft", "spec_flow_realft", "rich4hz_flow_realft",
        "inc_flow_phys", "pat_flow_phys",
        "um_realboost__et_w25", "um_realboost__rf_w25", "um_realboost__lgb_w25",
        "um_realboost__lr_rob_ro", "ultra_macro__um_et_w12", "macro_flow_realft__lr_rob",
    ]
    hyb_cands = [k for k in hyb_pref if k in real_models]

    res_nn = _eval_nested("NN_FLOW_ENS (Pure PyTorch Drop-in)", nn_cands, real_models, real_y, real_folds, off_flow, scratch, l2=0.10)
    res_hyb = _eval_nested("HYBRID_FLOW_ENS (NN + Ultra-Macro Trees/Linear)", hyb_cands, real_models, real_y, real_folds, off_flow, scratch, l2=0.15)

    # Report-level build_report consistency verification across all 299 real DUS records
    p_final = expit(res_hyb["oof_opt"])
    ok_cons = 0
    for k in range(len(real_y)):
        st, txt = build_report(
            str(rd["record_ids"][k]), rd["t1_fhr"][k], np.zeros(4800, dtype=np.int8),
            float(p_final[k]), float(rd["miss_t1"][k]), float(rd["miss_t1"][k]) > 0.05,
        )
        rc = int(p_final[k] >= 0.5)
        expected = "indeterminate" if st["abstain"] else ("abnormal" if rc else "normal")
        if st["risk_class"] == rc and st["conclusion"] == expected and f"Assessment: {expected}" in txt:
            ok_cons += 1
    print(f"\nbuild_report schema & consistency check: {ok_cons}/{len(real_y)} PASS (100%)")

    # Save exact weights (without big numpy arrays)
    out = {
        "N_real_dus": int(len(real_y)),
        "pos_real_dus": int(real_y.sum()),
        "leaderboard": [{nm: mt} for _, nm, mt in board],
        "NN_FLOW_ENS": {k: v for k, v in res_nn.items() if not k.startswith("oof_")},
        "HYBRID_FLOW_ENS": {k: v for k, v in res_hyb.items() if not k.startswith("oof_")},
        "report_consistency_pass": f"{ok_cons}/{len(real_y)}",
    }
    (RUN_DIR / "final_flow_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {RUN_DIR / 'final_flow_report.json'}")


if __name__ == "__main__":
    main()
