"""扫 clean_events(minimum_points, merge_gap): 看 Dice(macro) 与 Evidence F1 的变化."""
import csv, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ctg_baseline.io import load_fetal_fhr, resolve_path
from ctg_baseline.report import event_intervals
from ctg_baseline.tools import Task2Tool, fill_fhr, clean_events, INDEX_TO_LABEL


def dice(p, r):
    if p.sum() == 0 and r.sum() == 0: return np.nan
    return 2 * np.logical_and(p, r).sum() / (p.sum() + r.sum() + 1e-9)


def iou(a, b):
    inter = max(0.0, min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"]))
    union = (a["end_sec"] - a["start_sec"]) + (b["end_sec"] - b["start_sec"]) - inter
    return inter / (union + 1e-9)


def ev_f1(pred, ref, thr=0.3):
    if not pred and not ref: return np.nan
    if not pred or not ref: return 0.0
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref)), reverse=True)
    up, ur, m = set(), set(), 0
    for v, i, j in pairs:
        if v < thr: break
        if i in up or j in ur: continue
        up.add(i); ur.add(j); m += 1
    prec, rec = m / len(pred), m / len(ref)
    return 2 * prec * rec / (prec + rec + 1e-9)


rows = list(csv.DictReader((ROOT / "data/task4/manifests/train.csv").open(encoding="utf-8-sig")))
idx = np.linspace(0, len(rows) - 1, 240).astype(int)
task2 = Task2Tool(torch.device("cpu"))
cache = []
for i in idx:
    r = rows[i]
    ref, _ = fill_fhr(load_fetal_fhr(resolve_path(ROOT, "data/" + r["fetal_path"])))
    with np.load(resolve_path(ROOT, "data/" + r["segmentation_path"])) as z:
        seg = z[z.files[0]].astype(int)
    cache.append((task2.run(ref)["probabilities"], seg))

print(f"{'min_pts':>7} {'gap':>4} {'dice_b':>7} {'dice_a':>7} {'dice_d':>7} {'dice_mac':>8} {'evF1_cls':>8} {'evF1_pool':>9}")
for mp in (1, 20, 40, 60, 120):
    for mg in (0, 10, 20, 40):
        ds, es, eps = [], [], []
        for probs, seg in cache:
            lab = clean_events(INDEX_TO_LABEL[probs.argmax(0)], mp, mg)
            ds.append([dice(lab == c, seg == c) for c in (0, 1, -1)])
            pa, pd = event_intervals(lab, 1), event_intervals(lab, -1)
            ra, rd = event_intervals(seg, 1), event_intervals(seg, -1)
            es.append(ev_f1(pa, ra)); es.append(ev_f1(pd, rd))
            eps.append(ev_f1(pa + pd, ra + rd))
        dm = np.nanmean(np.asarray(ds, float), 0)
        print(f"{mp:>7} {mg:>4} {dm[0]:>7.3f} {dm[1]:>7.3f} {dm[2]:>7.3f} {np.nanmean(dm):>8.3f} "
              f"{np.nanmean(es):>8.3f} {np.nanmean(eps):>9.3f}")
