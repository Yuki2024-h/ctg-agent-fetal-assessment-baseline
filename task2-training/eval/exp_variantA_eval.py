"""实验2: 变体A(双通道) + 估计基线, 在 Task4 标签上评测.

扫描: 减速降权系数 SCALES; 幅度过滤阈值 THRESH (相对估计基线, bpm).
基线估计: detect_baseline(600s 中值), 与任务4推理时可得的信息完全一致.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctg_baseline.io import load_fetal_fhr, resolve_path
from ctg_baseline.models.task2 import build_task2_model
from ctg_baseline.report import event_intervals
from ctg_baseline.signal_processing import detect_baseline
from ctg_baseline.tools import INDEX_TO_LABEL, clean_events, fill_fhr
from local_eval import dice, match_events, mean, seg_labels, stratified

N = 400
SCALES = (1.0, 0.5, 0.2, 0.1, 0.05)
THRESH = (10, 15, 18)

rows = stratified(list(csv.DictReader(
    (ROOT / "data/task4/manifests/train.csv").open(encoding="utf-8-sig"))), N)

model = build_task2_model(in_channels=2)
ck = torch.load(ROOT / "task2_train/1212-加基线变体A/best (1).pt",
                map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"])
model.eval()


def amp_filter(labels, fhr, base, thresh):
    # FIGO: 事件需相对基线达到 thresh bpm (时长已由 clean_events 保证 >=15s)
    out = labels.copy()
    for c in (1, -1):
        idx = np.flatnonzero(out == c)
        if not len(idx):
            continue
        for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            dev = fhr[r] - base[r]
            amp = dev.max() if c == 1 else -dev.min()
            if amp < thresh:
                out[r] = 0
    return out


res = {s: {"dice": [], "ev": []} for s in SCALES}
res_f = {(s, t): {"dice": [], "ev": []} for s in SCALES for t in THRESH}

for k, row in enumerate(rows):
    raw = load_fetal_fhr(resolve_path(ROOT, "data/" + row["fetal_path"]))
    fhr, _ = fill_fhr(raw)
    est = detect_baseline(np.where(np.isfinite(raw), raw, np.nan), window_sec=600)
    x = np.stack([np.clip((fhr - 110.0) / 50.0, -1.2, 2.0),
                  np.clip((est - 140.0) / 20.0, -1.2, 2.0)])
    with torch.no_grad():
        probs = model(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()
    seg = seg_labels(resolve_path(ROOT, "data/" + row["segmentation_path"]))
    ra, rd = event_intervals(seg, 1), event_intervals(seg, -1)

    for s in SCALES:
        p = probs.copy()
        p[2] *= s  # 第2通道=减速, 降权后 argmax
        lab = clean_events(INDEX_TO_LABEL[p.argmax(0)])
        res[s]["dice"].append([dice(lab == c, seg == c) for c in (0, 1, -1)])
        res[s]["ev"].append(match_events(event_intervals(lab, 1), ra))
        res[s]["ev"].append(match_events(event_intervals(lab, -1), rd))
        for t in THRESH:
            labf = amp_filter(lab, fhr, est, t)
            res_f[(s, t)]["dice"].append([dice(labf == c, seg == c) for c in (0, 1, -1)])
            res_f[(s, t)]["ev"].append(match_events(event_intervals(labf, 1), ra))
            res_f[(s, t)]["ev"].append(match_events(event_intervals(labf, -1), rd))
    if (k + 1) % 100 == 0:
        print(f"[{k+1}/{N}]", flush=True)


def summarize(dct):
    dm = np.nanmean(np.asarray(dct["dice"], float), axis=0)
    return dm, mean(dct["ev"])


print(f"\n=== 变体A(2ch) + 估计基线, n={N} (单通道复现参照: macro 0.602, evF1 0.683) ===")
print(f"{'scale':>6} {'dice_b':>7} {'dice_a':>7} {'dice_d':>7} {'macro':>7} {'evF1':>7}")
for s in SCALES:
    dm, ev = summarize(res[s])
    print(f"{s:>6} {dm[0]:>7.3f} {dm[1]:>7.3f} {dm[2]:>7.3f} {np.nanmean(dm):>7.3f} {ev:>7.3f}")

print(f"\n=== 叠加幅度过滤 (相对估计基线, 时长>=15s 已保证) ===")
print(f"{'scale':>6} {'bpm':>4} {'dice_b':>7} {'dice_a':>7} {'dice_d':>7} {'macro':>7} {'evF1':>7}")
for (s, t), dct in res_f.items():
    dm, ev = summarize(dct)
    print(f"{s:>6} {t:>4} {dm[0]:>7.3f} {dm[1]:>7.3f} {dm[2]:>7.3f} {np.nanmean(dm):>7.3f} {ev:>7.3f}")
