"""多尺度基线模型在 Task4 标签上评测.

用法:
  python task2-training/eval/exp_multiscale_eval.py --ckpt <best.pt> --scales 600,120
与 exp_variantA_eval_v2.py 同协议 (n=400 分层, 估计基线, 单遍推理).
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scales", default="600", help="与训练时一致, 逗号分隔秒数")
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    scales = [int(s) for s in (t.strip() for t in args.scales.split(",")) if s]

    rows = stratified(list(csv.DictReader(
        (ROOT / "data/task4/manifests/train.csv").open(encoding="utf-8-sig"))), args.n)
    model = build_task2_model(in_channels=1 + len(scales))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    res = {"dice": [], "ev": []}
    for k, row in enumerate(rows):
        raw = load_fetal_fhr(resolve_path(ROOT, "data/" + row["fetal_path"]))
        fhr, _ = fill_fhr(raw)
        chans = [np.clip((fhr - 110.0) / 50.0, -1.2, 2.0)]
        for s in scales:
            est = detect_baseline(np.where(np.isfinite(raw), raw, np.nan), window_sec=s)
            chans.append(np.clip((est - 140.0) / 20.0, -1.2, 2.0))
        x = np.stack(chans)
        with torch.no_grad():
            probs = model(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()
        seg = seg_labels(resolve_path(ROOT, "data/" + row["segmentation_path"]))
        lab = clean_events(INDEX_TO_LABEL[probs.argmax(0)])
        res["dice"].append([dice(lab == c, seg == c) for c in (0, 1, -1)])
        res["ev"].append(match_events(event_intervals(lab, 1), event_intervals(seg, 1)))
        res["ev"].append(match_events(event_intervals(lab, -1), event_intervals(seg, -1)))
        if (k + 1) % 100 == 0:
            print(f"[{k+1}/{len(rows)}]", flush=True)

    dm = np.nanmean(np.asarray(res["dice"], float), axis=0)
    print(f"\n=== ckpt={args.ckpt} scales={scales}, n={len(rows)} ===")
    print(f"dice_b {dm[0]:.3f}  dice_a {dm[1]:.3f}  dice_d {dm[2]:.3f}  "
          f"macro {np.nanmean(dm):.3f}  evF1 {mean(res['ev']):.3f}")


if __name__ == "__main__":
    main()
