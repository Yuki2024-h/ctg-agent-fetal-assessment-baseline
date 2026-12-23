"""Shared data loading, 14-channel 4 Hz tensor builder, splits, and metrics for task3_next."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
import sys

sys.path.insert(0, "D:/codabench/team")
from task3.evaluation import split as team_split  # noqa: E402

WAVES_PATH = "D:/codabench/team/runs/task3/train.waves.npy"
SEG_PATH = "D:/codabench/team/runs/task3/upgrade/seg.npy"
META_PATH = "D:/codabench/team/runs/task3/research/index.npz"
TRAIN_NPZ = "D:/codabench/team/runs/task3/train.npz"
PUB_PATH = "D:/codabench/team/runs/task3/upgrade/public.npy"
CLINICAL_PATH = "D:/codabench/task3_next/clinical_feats.npz"


def load_meta():
    m = np.load(META_PATH)
    return {
        "y": m["y"].astype(np.int64),
        "groups": m["groups"].astype(np.int64),
        "alignment": m["alignment"].astype(np.float32),
        "x339": m["x"].astype(np.float32),
    }


def get_split(groups: np.ndarray):
    return team_split(groups)


def get_group_kfold(groups: np.ndarray, n_splits: int = 5, seed: int = 77731):
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    folds = np.array_split(perm, n_splits)
    out = []
    for k in range(n_splits):
        va_set = set(folds[k].tolist())
        va_mask = np.array([g in va_set for g in groups], dtype=bool)
        tr_idx = np.flatnonzero(~va_mask)
        va_idx = np.flatnonzero(va_mask)
        out.append((tr_idx, va_idx))
    return out


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    pred = (prob >= thr).astype(np.int64)
    auroc = float(roc_auc_score(y_true, prob))
    ap = float(average_precision_score(y_true, prob))
    f1 = float(f1_score(y_true, pred, zero_division=0))
    nmcc = float((matthews_corrcoef(y_true, pred) + 1.0) * 0.5)
    brier = float(np.mean((prob - y_true) ** 2))
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return {
        "auroc": auroc,
        "ap": ap,
        "f1": f1,
        "nmcc": nmcc,
        "brier": brier,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def eval_report(y_true: np.ndarray, prob: np.ndarray, align: np.ndarray, label: str = "", thr: float = 0.5) -> dict:
    res = compute_metrics(y_true, prob, thr)
    e = align < 0
    l = align > 0
    if e.any():
        res["early_auc"] = float(roc_auc_score(y_true[e], prob[e]))
    if l.any():
        res["late_auc"] = float(roc_auc_score(y_true[l], prob[l]))
    if label:
        print(
            f"  {label:24s} | AUC={res['auroc']:.5f} (E={res.get('early_auc',0):.5f} L={res.get('late_auc',0):.5f}) "
            f"| AP={res['ap']:.5f} | F1={res['f1']:.5f} | nMCC={res['nmcc']:.5f} | Brier={res['brier']:.5f}",
            flush=True,
        )
    return res


def build_wave_channels(wave: np.ndarray, probs: np.ndarray | None = None, downsample: int = 2) -> np.ndarray:
    """Build rich multi-channel tensor from a single FHR array of length T (4800 or 7200).

    Strictly single-window normalization only. Returns float16/float32 (C, T // downsample).
    """
    x = np.asarray(wave, dtype=np.float32)
    T = x.shape[0]
    valid = np.isfinite(x) & (x >= 50.0) & (x <= 210.0)
    zero = (x == 0.0).astype(np.float32)
    if valid.any():
        idx = np.flatnonzero(valid)
        filled = np.interp(np.arange(T), idx, x[idx]).astype(np.float32)
        mu = float(x[valid].mean())
        sd = max(float(x[valid].std()), 3.0)
    else:
        filled = np.full(T, 140.0, dtype=np.float32)
        mu, sd = 140.0, 5.0

    # Local baselines computed at 2s resolution for speed (exact single-window)
    k = 8
    n2 = T // k
    sec2 = filled[: n2 * k].reshape(n2, k).mean(1)
    base_fast = np.repeat(median_filter(sec2, size=45, mode="nearest"), k)   # 90 s
    base_slow = np.repeat(median_filter(sec2, size=151, mode="nearest"), k)  # 302 s
    if base_fast.size < T:
        base_fast = np.pad(base_fast, (0, T - base_fast.size), mode="edge")
        base_slow = np.pad(base_slow, (0, T - base_slow.size), mode="edge")

    res_slow = filled - base_slow
    res_fast = filled - base_fast

    d1 = np.diff(filled, prepend=filled[0])
    d4 = np.zeros_like(filled)
    d4[4:] = filled[4:] - filled[:-4]
    d16 = np.zeros_like(filled)
    d16[16:] = filled[16:] - filled[:-16]

    # Rolling std at 15s (60 pts) and 60s (240 pts)
    m15 = uniform_filter1d(filled, 60, mode="nearest")
    s15 = np.sqrt(np.maximum(uniform_filter1d(filled * filled, 60, mode="nearest") - m15 * m15, 0.0))
    m60 = uniform_filter1d(filled, 240, mode="nearest")
    s60 = np.sqrt(np.maximum(uniform_filter1d(filled * filled, 240, mode="nearest") - m60 * m60, 0.0))

    ch = [
        (filled - 140.0) / 20.0,
        (filled - mu) / sd,
        res_slow / 15.0,
        res_fast / 15.0,
        np.arcsinh(d1 / 1.5),
        np.arcsinh(d4 / 3.0),
        np.arcsinh(d16 / 6.0),
        (np.log1p(s15) - 1.5),
        (np.log1p(s60) - 1.8),
        valid.astype(np.float32),
        zero,
    ]
    if probs is not None:
        ch.extend([probs[0], probs[1], probs[2]])
    # Keep normalized time position within current window [-1, 1]
    ch.append(np.linspace(-1.0, 1.0, T, dtype=np.float32))
    arr = np.stack(ch, axis=0).clip(-8.0, 8.0)

    if downsample > 1:
        # Pool cleanly: mean for smooth/prob/mask, max-abs preserved via reshape + extra channels for high-freq!
        C, L = arr.shape
        L2 = L // downsample
        if downsample == 2:
            a2 = arr[:, : L2 * 2].reshape(C, L2, 2)
            # Keep raw odd/even for d1 and fhr? Mean for most, min/max for res_slow & valid_mask!
            mean_c = a2.mean(axis=2)
            # Add sharp-dip min(res_slow) and max(|d1|) and min(valid) so zero information lost!
            dip = a2[2].min(axis=1, keepdims=True).T
            pk = a2[2].max(axis=1, keepdims=True).T
            jmax = np.abs(a2[4]).max(axis=1, keepdims=True).T
            mean_c[9] = a2[9].min(axis=1)  # any missing inside 0.5s
            mean_c[10] = a2[10].max(axis=1)
            arr = np.vstack([mean_c, dip, pk, jmax])
        else:
            arr = arr[:, : L2 * downsample].reshape(C, L2, downsample).mean(axis=2)
    return arr.astype(np.float16)


def build_pair_30m_wave(w_early: np.ndarray, w_late: np.ndarray) -> np.ndarray:
    """Assemble exact 30-min (7200,) FHR from an overlapping pair (w_early[2400:] == w_late[:2400])."""
    return np.concatenate([w_early[:2400], w_late], axis=0)


def build_pair_30m_seg(s_early: np.ndarray, s_late: np.ndarray) -> np.ndarray:
    """Assemble 30-min (3, 7200) Task 2 probs, averaging the shared 10-min overlap."""
    mid = 0.5 * (s_early[:, 2400:] + s_late[:, :2400])
    return np.concatenate([s_early[:, :2400], mid, s_late[:, 2400:]], axis=1)


def find_best_threshold(y_true: np.ndarray, prob: np.ndarray, metric: str = "f1_nmcc") -> float:
    best_thr, best_val = 0.5, -1.0
    for thr in np.linspace(0.25, 0.75, 101):
        pred = (prob >= thr).astype(np.int64)
        if pred.sum() == 0 or pred.sum() == len(pred):
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        nmcc = (matthews_corrcoef(y_true, pred) + 1.0) * 0.5
        if metric == "f1":
            val = f1
        elif metric == "nmcc":
            val = nmcc
        else:
            val = 0.5 * (f1 + nmcc)
        if val > best_val:
            best_val = val
            best_thr = float(thr)
    return best_thr
