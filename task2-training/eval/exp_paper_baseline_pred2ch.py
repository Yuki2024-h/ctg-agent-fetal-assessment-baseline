"""实验4: 论文掩码式基线 + 模型预测标签掩码 (可部署形态), Task2 验证集 208 条.

第一遍用 1ch 模型预测 -> clean_events -> 掩码 -> 论文 2.5 节基线.
只在验证集上评 (seed 42 分组), 避免训练集泄漏.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter, uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ctg_baseline.models.task2 import build_task2_model
from ctg_baseline.signal_processing import detect_baseline
from ctg_baseline.tools import INDEX_TO_LABEL, clean_events

LONG, SHORT = 4800, 481


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        col = {n: i for i, n in enumerate(f.readline().strip().split(","))}
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32,
                      usecols=(col["fhr"], col["baseline"], col["accAndDec"]))


def sliding_nanmedian(x, k, chunk=2048):
    xp = np.pad(x, (0, k - 1), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(xp, k)
    med = np.empty(len(x), dtype=np.float32)
    for i in range(0, len(x), chunk):
        med[i:i + chunk] = np.nanmedian(w[i:i + chunk], axis=1)
    return med


def paper_baseline(fhr, labels):
    L = np.where(labels == 0, fhr, np.nan).astype(np.float32)
    k = min(LONG, len(L))
    mask = (labels == 0).astype(np.float32)
    s = uniform_filter1d(np.pad(mask, (0, k - 1), mode="edge"), size=k, mode="nearest")[:len(L)]
    L_ref = sliding_nanmedian(L, k)
    L_ref[s < 0.1] = np.nan
    idx = np.arange(len(L_ref))
    ok = np.isfinite(L_ref)
    if not ok.any():
        return np.full(len(fhr), np.nanmedian(fhr), dtype=np.float32)
    L_ref = np.interp(idx, idx[ok], L_ref[ok])
    Lp = L.copy()
    Lp[(labels == 0) & (np.abs(L - L_ref) > 15)] = np.nan
    ok = np.isfinite(Lp)
    Lp = np.interp(idx, idx[ok], Lp[ok])
    return median_filter(Lp, size=min(SHORT, len(Lp)), mode="nearest")


# 复现训练脚本的分组: 同 seed 的 val 侧路径
windows = []
with open(ROOT / "data/task2/manifests/train_windows.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        windows.append(r["fhr_path"])
paths = sorted(set(windows))
rng = np.random.default_rng(42)
rng.shuffle(paths)
n_val = max(1, int(round(len(paths) * 0.15)))
val_paths = paths[:n_val]

model = build_task2_model(in_channels=2)
ck = torch.load(ROOT / "task2_train_output/1212-加预估基线/best (2).pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"])
model.eval()

stats = {"pred_mask": {"rmse": [], "mae": []}, "median600": {"rmse": [], "mae": []}}
for j, p in enumerate(val_paths):
    a = load(ROOT / "data" / p)
    fhr, base, lab_true = a[:, 0], a[:, 1], a[:, 2].astype(int)
    valid = (fhr >= 50) & (fhr <= 210)
    if valid.sum() < 1000:
        continue
    idx = np.arange(len(fhr))
    fhr_f = fhr.copy()
    fhr_f[~valid] = np.interp(idx[~valid], idx[valid], fhr[valid])
    est_m = detect_baseline(np.where(valid, fhr, np.nan), window_sec=600)
    x = np.stack([np.clip((fhr_f - 110.0) / 50.0, -1.2, 2.0),
                  np.clip((est_m - 140.0) / 20.0, -1.2, 2.0)])
    with torch.no_grad():
        probs = model(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()
    lab_pred = clean_events(INDEX_TO_LABEL[probs.argmax(0)])
    est_p = paper_baseline(fhr_f, lab_pred)
    for tag, est in (("pred_mask", est_p), ("median600", est_m)):
        d = est[valid] - base[valid]
        stats[tag]["rmse"].append(float(np.sqrt(np.mean(d ** 2))))
        stats[tag]["mae"].append(float(np.mean(np.abs(d))))
    if (j + 1) % 40 == 0:
        print(f"[{j+1}/{len(val_paths)}]", flush=True)

for tag, name in (("median600", "600s 中值(现状)"), ("pred_mask", "论文掩码法(预测标签)")):
    print(f"{name}: RMSE {np.mean(stats[tag]['rmse']):.2f} bpm, MAE {np.mean(stats[tag]['mae']):.2f} bpm")
