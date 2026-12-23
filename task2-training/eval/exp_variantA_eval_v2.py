"""实验2b: 可部署版(训练与推理均用估计基线) 在 Task4 标签上评测.

与 exp_variantA_eval.py 相同协议, 仅 checkpoint 换成 1212-加预估基线/best.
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
CKPT = ROOT / "task2_train_output/1212-加预估基线/best (2).pt"

rows = stratified(list(csv.DictReader(
    (ROOT / "data/task4/manifests/train.csv").open(encoding="utf-8-sig"))), N)

model = build_task2_model(in_channels=2)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"])
model.eval()

res = {"dice": [], "ev": []}

for k, row in enumerate(rows):
    raw = load_fetal_fhr(resolve_path(ROOT, "data/" + row["fetal_path"]))
    fhr, _ = fill_fhr(raw)
    est = detect_baseline(np.where(np.isfinite(raw), raw, np.nan), window_sec=600)
    x = np.stack([np.clip((fhr - 110.0) / 50.0, -1.2, 2.0),
                  np.clip((est - 140.0) / 20.0, -1.2, 2.0)])
    with torch.no_grad():
        probs = model(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()
    seg = seg_labels(resolve_path(ROOT, "data/" + row["segmentation_path"]))
    lab = clean_events(INDEX_TO_LABEL[probs.argmax(0)])
    res["dice"].append([dice(lab == c, seg == c) for c in (0, 1, -1)])
    res["ev"].append(match_events(event_intervals(lab, 1), event_intervals(seg, 1)))
    res["ev"].append(match_events(event_intervals(lab, -1), event_intervals(seg, -1)))
    if (k + 1) % 100 == 0:
        print(f"[{k+1}/{N}]", flush=True)

dm = np.nanmean(np.asarray(res["dice"], float), axis=0)
print(f"\n=== 可部署版(估计基线训练+推理), n={N} ===")
print(f"dice_b {dm[0]:.3f}  dice_a {dm[1]:.3f}  dice_d {dm[2]:.3f}  macro {np.nanmean(dm):.3f}  evF1 {mean(res['ev']):.3f}")
