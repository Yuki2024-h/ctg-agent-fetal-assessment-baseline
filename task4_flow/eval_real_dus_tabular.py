"""Evaluate saved tabular Flow 5-fold bundle(s) strictly out-of-fold on REAL Task 4 DUS -> Task1Tool outputs."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit

sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")
from common import compute_metrics  # noqa: E402
from extract_t4_features import extract_matrix  # noqa: E402
from train_flow_gbdt import _pred_tabresnet  # noqa: E402

RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")
REAL_FEATS_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_feats.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tab_flow_v1")
    ap.add_argument("--n-jobs", type=int, default=6)
    args = ap.parse_args()

    rd = np.load(REAL_PATH)
    real_idx, real_y = rd["real_idx"], rd["y"].astype(np.int64)
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds = gf["folds"]

    need_extract = True
    if REAL_FEATS_PATH.exists():
        rf = np.load(REAL_FEATS_PATH)
        if len(rf["X"]) == len(real_idx) and np.array_equal(rf["real_idx"], real_idx):
            X_real = np.nan_to_num(rf["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            need_extract = False
    if need_extract:
        print(f"Extracting phase-free features for {len(real_idx)} real DUS Task1Tool outputs...", flush=True)
        _, X_real = extract_matrix(rd["t1_fhr"].astype(np.float32), rd["probs2"].astype(np.float32), n_jobs=args.n_jobs)
        np.savez_compressed(REAL_FEATS_PATH, X=X_real.astype(np.float32), y=real_y, real_idx=real_idx)

    with (RUN_DIR / f"{args.tag}_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    real_oofs = {m: np.zeros(len(real_idx), dtype=np.float32) for m in ("lgb", "hgb", "lr_rg", "tabres")}
    for fold in range(5):
        rm = np.flatnonzero(folds[real_idx] == fold)
        if not len(rm):
            continue
        fb = bundle["folds"][fold]
        Xf = X_real[rm]
        lgb_ms = [lgb.Booster(model_str=s) for s in fb["lgb_str"]]
        real_oofs["lgb"][rm] = np.mean([m.predict(Xf, num_iteration=it, raw_score=True) for m, it in zip(lgb_ms, fb["lgb_iter"])], axis=0)
        real_oofs["hgb"][rm] = fb["hgb"].decision_function(Xf)
        Xq = np.clip(fb["qt"].transform(Xf), -5.0, 5.0).astype(np.float32)
        real_oofs["lr_rg"][rm] = fb["lr"].decision_function(Xq)
        real_oofs["tabres"][rm] = _pred_tabresnet(fb["tabres_states"], Xq, Xq.shape[1])

    # Merge into existing oof npz
    oof_p = RUN_DIR / f"{args.tag}_oof.npz"
    d = dict(np.load(oof_p))
    for m, arr in real_oofs.items():
        d[f"{m}_real_dus"] = arr
    d["real_idx"] = real_idx
    d["real_y"] = real_y
    np.savez_compressed(oof_p, **d)

    print(f"\n=== REAL DUS OOF (N={len(real_y)}, pos={int(real_y.sum())}) : {args.tag} ===")
    for nm, pr in [("off_native", rd["pn"]), ("off_flow", rd["pf"])]:
        r = compute_metrics(real_y, pr, 0.5)
        print(f"  {nm:16s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}")
    for m in ("lgb", "hgb", "lr_rg", "tabres"):
        r = compute_metrics(real_y, expit(real_oofs[m]), 0.5)
        print(f"  {m:16s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}")
    avg_tab = expit(np.mean([real_oofs[m] for m in ("lgb", "hgb", "lr_rg", "tabres")], axis=0))
    r = compute_metrics(real_y, avg_tab, 0.5)
    print(f"  {'tab_avg4':16s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}")


if __name__ == "__main__":
    main()
