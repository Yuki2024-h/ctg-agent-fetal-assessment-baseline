"""实验1: detect_baseline 从 FHR 估基线的精度, 以及按 FIGO 规则重标与原始标签的一致度.

对比对象: Task2 训练数据里标注好的 baseline / accAndDec 列.
抽样: 每 9 个录音取 1 个 (~155 条), CPU 约 1-2 分钟.
"""
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ctg_baseline.signal_processing import detect_accelerations_decelerations, detect_baseline

CLASSES = (0, 1, -1)


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        col = {n: i for i, n in enumerate(f.readline().strip().split(","))}
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32,
                      usecols=(col["fhr"], col["baseline"], col["accAndDec"]))


def to_index(lab):
    return np.where(lab == 1, 1, np.where(lab == -1, 2, 0))


files = sorted(glob.glob(str(ROOT / "data/task2/data/train/*.csv")))[::9]
stats = {w: {"rmse": [], "mae": []} for w in (600, 300)}
inter = {w: np.zeros(3) for w in stats}
pred_sum = {w: np.zeros(3) for w in stats}
ref_sum = {w: np.zeros(3) for w in stats}
ref_frac = np.zeros(3)
est_frac = {w: np.zeros(3) for w in stats}
n_used = 0

for path in files:
    a = load(path)
    fhr, base, lab = a[:, 0], a[:, 1], a[:, 2].astype(int)
    valid = (fhr >= 50) & (fhr <= 210)
    if valid.sum() < 1000:
        continue
    n_used += 1
    idx = np.arange(len(fhr))
    fhr_f = fhr.copy()
    fhr_f[~valid] = np.interp(idx[~valid], idx[valid], fhr[valid])  # 规则重标需要无 NaN 曲线
    nan_fhr = np.where(valid, fhr, np.nan)
    lab_idx = to_index(lab)
    for c in range(3):
        ref_frac[c] += (lab_idx == c).sum()

    for w in stats:
        est = detect_baseline(nan_fhr, window_sec=w)
        d = est[valid] - base[valid]
        stats[w]["rmse"].append(float(np.sqrt(np.mean(d ** 2))))
        stats[w]["mae"].append(float(np.mean(np.abs(d))))
        seg = detect_accelerations_decelerations(fhr_f, est)
        seg_idx = to_index(seg)
        for c in range(3):
            inter[w][c] += ((seg_idx == c) & (lab_idx == c)).sum()
            pred_sum[w][c] += (seg_idx == c).sum()
            ref_sum[w][c] += (lab_idx == c).sum()
            est_frac[w][c] += (seg_idx == c).sum()

tot = ref_frac.sum()
print(f"抽样录音 {n_used} 条, 总点数 {int(tot)}")
print(f"参考标签占比: baseline {ref_frac[0]/tot:.1%}  accel {ref_frac[1]/tot:.1%}  decel {ref_frac[2]/tot:.1%}")
for w in stats:
    print(f"\n中值滤波 {w}s 窗口:")
    print(f"  基线误差: 每录音 RMSE 均值 {np.mean(stats[w]['rmse']):.2f} bpm, MAE 均值 {np.mean(stats[w]['mae']):.2f} bpm")
    dice = 2 * inter[w] / np.maximum(pred_sum[w] + ref_sum[w], 1)
    print(f"  FIGO规则重标 vs 参考标签 Dice: baseline {dice[0]:.3f}  accel {dice[1]:.3f}  decel {dice[2]:.3f}")
    sf = est_frac[w] / tot
    print(f"  规则重标占比: baseline {sf[0]:.1%}  accel {sf[1]:.1%}  decel {sf[2]:.1%}")
