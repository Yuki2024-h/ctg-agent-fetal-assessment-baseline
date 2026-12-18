"""实验3: 论文(Information Sciences 2023, EMAU-Net 2.5节)掩码式基线估计精度.

方法: 用逐点标签做掩码剔除事件 -> 20min 长窗中值 -> 剔除偏离>15bpm -> 插值 -> 2min 短窗中值.
对比: CSV 标注基线列. 抽样与 exp_baseline_estimate.py 一致 (每9条取1条).
"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ctg_baseline.signal_processing import detect_baseline

LONG, SHORT = 4800, 481  # 20min / 2min @4Hz


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        col = {n: i for i, n in enumerate(f.readline().strip().split(","))}
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32,
                      usecols=(col["fhr"], col["baseline"], col["accAndDec"]))


def sliding_nanmedian(x, k, chunk=2048):
    # 论文式窗口 [n, n+k), 边缘用端点值补齐; x 中非基线点已置 NaN
    xp = np.pad(x, (0, k - 1), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(xp, k)
    med = np.empty(len(x), dtype=np.float32)
    for i in range(0, len(x), chunk):
        med[i:i + chunk] = np.nanmedian(w[i:i + chunk], axis=1)
    return med


def paper_baseline(fhr, labels):
    # fhr: 已插值的干净曲线; labels: {0 基线, 1 加速, -1 减速}
    L = np.where(labels == 0, fhr, np.nan).astype(np.float32)
    k = min(LONG, len(L))
    mask = (labels == 0).astype(np.float32)
    s = uniform_filter1d(np.pad(mask, (0, k - 1), mode="edge"), size=k, mode="nearest")[:len(L)]
    # 长窗中值参考基线; 窗口内基线点不足 10% 视为无效
    L_ref = sliding_nanmedian(L, k)
    L_ref[s < 0.1] = np.nan
    idx = np.arange(len(L_ref))
    ok = np.isfinite(L_ref)
    if not ok.any():
        return np.full(len(fhr), np.nanmedian(fhr), dtype=np.float32)
    L_ref = np.interp(idx, idx[ok], L_ref[ok])
    # 偏离参考基线 >15bpm 的基线点剔除, 再线性插值
    Lp = L.copy()
    Lp[(labels == 0) & (np.abs(L - L_ref) > 15)] = np.nan
    ok = np.isfinite(Lp)
    Lp = np.interp(idx, idx[ok], Lp[ok])
    return median_filter(Lp, size=min(SHORT, len(Lp)), mode="nearest")


files = sorted(glob.glob(str(ROOT / "data/task2/data/train/*.csv")))[::9]
stats = {"paper": {"rmse": [], "mae": []}, "median600": {"rmse": [], "mae": []}}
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
    fhr_f[~valid] = np.interp(idx[~valid], idx[valid], fhr[valid])
    est_p = paper_baseline(fhr_f, lab)
    est_m = detect_baseline(np.where(valid, fhr, np.nan), window_sec=600)
    for tag, est in (("paper", est_p), ("median600", est_m)):
        d = est[valid] - base[valid]
        stats[tag]["rmse"].append(float(np.sqrt(np.mean(d ** 2))))
        stats[tag]["mae"].append(float(np.mean(np.abs(d))))

print(f"抽样录音 {n_used} 条")
for tag, name in (("median600", "600s 中值滤波(现状)"), ("paper", "论文掩码法(真实标签掩码)")):
    print(f"{name}: RMSE {np.mean(stats[tag]['rmse']):.2f} bpm, MAE {np.mean(stats[tag]['mae']):.2f} bpm")
