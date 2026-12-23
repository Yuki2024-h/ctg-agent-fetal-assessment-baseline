"""Task2 数据分布分析: 点级/录音级/窗口级标签占比、事件时长、缺失率."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "task2" / "data" / "train"
MANIFEST = ROOT / "data" / "task2" / "manifests" / "train_windows.csv"
SR = 4  # 4800 点 = 20 min

windows = []
with open(MANIFEST, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        windows.append((r["fhr_path"], int(r["window_start_sample"]), int(r["window_end_sample"])))

# 窗口清单里每个录音有几个窗口
win_per_path = Counter(p for p, _, _ in windows)
win_by_path = {}
for p, s, e in windows:
    win_by_path.setdefault(p, []).append((s, e))

point_counts = Counter()
event_lens = {1: [], -1: []}
per_rec = []          # (accel_frac, decel_frac, has_acc, has_dec, missing_frac, length)
win_stats = {1: [], -1: []}  # 每窗口内事件点占比
win_empty = {1: 0, -1: 0}
base_vals = []
fhr_zero_total = 0
point_total = 0

from glob import glob
for path in sorted(glob(str(DATA / "*.csv"))):
    with open(path, encoding="utf-8-sig") as f:
        col = {n: i for i, n in enumerate(f.readline().strip().split(","))}
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32,
                   usecols=(col["fhr"], col["baseline"], col["accAndDec"]))
    fhr, base, lab = a[:, 0], a[:, 1], a[:, 2].astype(int)
    point_total += len(lab)
    fhr_zero_total += int((fhr == 0).sum())
    base_vals.append(base)
    for c in (0, 1, -1):
        point_counts[c] += int((lab == c).sum())
    for c in (1, -1):
        idx = np.flatnonzero(lab == c)
        if len(idx):
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            event_lens[c].extend(len(r) / SR for r in runs)
    per_rec.append((float((lab == 1).mean()), float((lab == -1).mean()), bool((lab == 1).any()),
                    bool((lab == -1).any()), float((fhr == 0).mean()), len(lab)))
    rel = path.split("task2/data/train/")[-1].replace("\\", "/")
    rel = "task2/data/train/" + rel.split("/")[-1]
    for s, e in win_by_path.get(rel, []):
        w = lab[s:e]
        for c in (1, -1):
            frac = float((w == c).mean())
            win_stats[c].append(frac)
            if frac == 0:
                win_empty[c] += 1

tot = sum(point_counts.values())
print(f"录音数 {len(per_rec)}  窗口数 {len(windows)}  总点数 {tot}")
print(f"点级占比: baseline {point_counts[0]/tot:.1%}  accel {point_counts[1]/tot:.1%}  decel {point_counts[-1]/tot:.1%}")
print(f"FHR 缺失(0)率: {fhr_zero_total/point_total:.2%}")
base_all = np.concatenate(base_vals)
print(f"baseline 列: min {base_all.min():.0f}  max {base_all.max():.0f}  均值 {base_all.mean():.1f}  0值占比 {(base_all==0).mean():.2%}")

pa = np.array([r[0] for r in per_rec]); pd_ = np.array([r[1] for r in per_rec])
print(f"录音级 accel 占比: 均值 {pa.mean():.1%}  中位 {np.median(pa):.1%}  >0 的录音 {np.mean(pa>0):.1%}")
print(f"录音级 decel 占比: 均值 {pd_.mean():.1%}  中位 {np.median(pd_):.1%}  >0 的录音 {np.mean(pd_>0):.1%}")
print(f"无任何 accel 的录音 {np.mean(~np.array([r[2] for r in per_rec])):.1%}  无任何 decel 的录音 {np.mean(~np.array([r[3] for r in per_rec])):.1%}")
lens = np.array([r[5] for r in per_rec]) / SR / 60
print(f"录音时长(min): 中位 {np.median(lens):.0f}  范围 {lens.min():.0f}~{lens.max():.0f}  每录音窗口数中位 {np.median(list(win_per_path.values())):.0f}")

for c, name in ((1, "accel"), (-1, "decel")):
    ev = np.array(event_lens[c])
    print(f"{name} 事件: 共 {len(ev)} 个, 时长(s) 中位 {np.median(ev):.0f}  P10 {np.percentile(ev,10):.0f}  P90 {np.percentile(ev,90):.0f}  "
          f"<15s 的事件占比 {(ev < 15).mean():.1%} (占总事件点 {(ev[ev<15].sum()/ev.sum()):.1%})")
    ws = np.array(win_stats[c])
    print(f"{name} 窗口级: 无事件的窗口 {win_empty[c]/len(ws):.1%}  (共 {len(ws)} 窗口)")
