"""本地评测: 用 task4 训练标签近似官方 7 指标 (train 上评估, 绝对值偏乐观, 看相对量级).

mode a: 真值 FHR 输入, 评 Task2 / Task3-native / 报告链路 (快)
mode b: 完整 DUS 链路, 加 Task1 重建 + Task3-flow (每条 ~77s CPU)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.io import load_fetal_fhr, resolve_path
from ctg_baseline.report import build_report, event_intervals
from ctg_baseline.tools import Task1Tool, Task2Tool, Task3Tool, fill_fhr


def stratified(rows, n):
    # 按 risk_label 分层均匀抽样
    groups = {}
    for r in rows:
        groups.setdefault(r["risk_label"], []).append(r)
    out = []
    per = max(1, n // len(groups))
    for g in groups.values():
        idx = np.linspace(0, len(g) - 1, min(per, len(g))).astype(int)
        out += [g[i] for i in idx]
    return out


def dice(pred, ref):
    if pred.sum() == 0 and ref.sum() == 0:
        return np.nan
    return 2 * np.logical_and(pred, ref).sum() / (pred.sum() + ref.sum() + 1e-9)


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s_sorted = scores[order]
    i = 0
    while i < len(scores):  # 并列分数取平均秩
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def clf_metrics(probs, labels):
    p, y = np.asarray(probs, float), np.asarray(labels, int)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {"auroc": auroc(p, y), "f1": f1, "mcc_norm": (mcc + 1) / 2}


def iou(a, b):
    # a/b: {"start_sec", "end_sec"} (report.event_intervals 的输出格式)
    inter = max(0.0, min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"]))
    union = (a["end_sec"] - a["start_sec"]) + (b["end_sec"] - b["start_sec"]) - inter
    return inter / (union + 1e-9)


def match_events(pred, ref, thr=0.3):
    # 贪心一对一: 按 IoU 降序配对
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref)), reverse=True)
    used_p, used_r, matched = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_r:
            continue
        used_p.add(i); used_r.add(j); matched += 1
    prec = matched / len(pred) if pred else np.nan
    rec = matched / len(ref) if ref else np.nan
    if not pred or not ref:
        return np.nan
    return 2 * prec * rec / (prec + rec + 1e-9)


def f1_binary(pred, ref):
    tp = int(((pred == 1) & (ref == 1)).sum()); fp = int(((pred == 1) & (ref == 0)).sum())
    fn = int(((pred == 0) & (ref == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn + 1e-9)


def seg_labels(path):
    with np.load(path) as z:
        return z[z.files[0]].astype(int)


def mean(x):
    x = [v for v in x if np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("a", "b"), required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--task2-checkpoint", type=Path, default=None,
                    help="覆盖 Task2 权重; 默认用发布版")
    ap.add_argument("--tag", default="", help="结果文件名后缀, 区分不同权重")
    args = ap.parse_args()
    dev = torch.device("cpu")
    rows = list(csv.DictReader((ROOT / "data/task4/manifests/train.csv").open(encoding="utf-8-sig")))
    if args.mode == "b":
        rows = stratified(rows, min(args.n, 400))  # 与 a 的分层对齐
    else:
        rows = stratified(rows, args.n)

    task2 = Task2Tool(dev, args.task2_checkpoint) if args.task2_checkpoint else Task2Tool(dev)
    task3_native = Task3Tool(dev, CHECKPOINTS["task3_native"])
    task3_flow = Task3Tool(dev, CHECKPOINTS["task3_flow"]) if args.mode == "b" else None
    task1 = Task1Tool(dev) if args.mode == "b" else None

    dices, metrics_native, risks, ys = [], [], [], []
    concl_n, evid_n, evid_n_pool = [], [], []
    recon_rmse, recon_mae, covs = [], [], []
    metrics_flow, concl_f, evid_f = [], [], []
    dice_flow = []
    for k, row in enumerate(rows):
        ref_raw = load_fetal_fhr(resolve_path(ROOT, "data/" + row["fetal_path"]))
        ref, missing = fill_fhr(ref_raw)
        seg = seg_labels(resolve_path(ROOT, "data/" + row["segmentation_path"]))
        y = int(row["risk_label"])

        # --- Task2 on 真值 FHR ---
        t2 = task2.run(ref)
        dices.append([dice(t2["labels"] == c, seg == c) for c in (0, 1, -1)])
        t3 = task3_native.run(ref, t2["probabilities"])
        risks.append(t3["risk_probability"]); ys.append(y)
        rep, _ = build_report(row["record_id"], ref, t2["labels"], t3["risk_probability"], missing, False)
        concl_n.append((rep["conclusion"] == "abnormal") == (y == 1))
        evid_n.append(match_events(event_intervals(t2["labels"], 1), event_intervals(seg, 1)))
        evid_n.append(match_events(event_intervals(t2["labels"], -1), event_intervals(seg, -1)))
        evid_n_pool.append(match_events(event_intervals(t2["labels"], 1) + event_intervals(t2["labels"], -1),
                                        event_intervals(seg, 1) + event_intervals(seg, -1)))
        metrics_native.append(None)  # 汇总时统一算

        if args.mode == "b":
            r1 = task1.run(resolve_path(ROOT, "data/" + row["wav_path"]), 32)
            rec_f = r1["fhr"]
            valid = np.isfinite(ref_raw)
            recon_rmse.append(float(np.sqrt(np.mean((rec_f[valid] - ref_raw[valid]) ** 2))) if valid.any() else np.nan)
            recon_mae.append(float(np.mean(np.abs(rec_f[valid] - ref_raw[valid]))) if valid.any() else np.nan)
            covs.append(r1["coverage"])
            t2f = task2.run(rec_f)
            dice_flow.append([dice(t2f["labels"] == c, seg == c) for c in (0, 1, -1)])
            t3f = task3_flow.run(rec_f, t2f["probabilities"])
            metrics_flow.append((t3f["risk_probability"], y))
            repf, _ = build_report(row["record_id"], rec_f, t2f["labels"], t3f["risk_probability"],
                                   r1["missing_rate"], r1["coverage"] < 0.95)
            concl_f.append((repf["conclusion"] == "abnormal") == (y == 1))
            evid_f.append(match_events(event_intervals(t2f["labels"], 1), event_intervals(seg, 1)))
            evid_f.append(match_events(event_intervals(t2f["labels"], -1), event_intervals(seg, -1)))
            print(f"[{k+1}/{len(rows)}] {row['record_id']} done cov={r1['coverage']:.3f}", flush=True)

    dm = np.nanmean(np.asarray(dices, float), axis=0)
    m = clf_metrics(risks, ys)
    out = {
        "mode": args.mode, "n": len(rows),
        "task2_dice": {"baseline": float(dm[0]), "accel": float(dm[1]), "decel": float(dm[2]), "macro": float(np.nanmean(dm))},
        "task3_native": m,
        "report_conclusion_acc": float(np.mean(concl_n)),
        "evidence_f1_mean": mean(evid_n), "evidence_f1_pooled": mean(evid_n_pool),
        "abstain_rate_at_0.95": float(np.mean(np.asarray(covs) < 0.95)) if covs else None,
    }
    if args.mode == "b":
        dfm = np.nanmean(np.asarray(dice_flow, float), axis=0)
        mf = clf_metrics([p for p, _ in metrics_flow], [y for _, y in metrics_flow])
        out.update({
            "task1_rmse": mean(recon_rmse), "task1_mae": mean(recon_mae),
            "task1_coverage_mean": mean(covs),
            "flow_dice": {"baseline": float(dfm[0]), "accel": float(dfm[1]), "decel": float(dfm[2]), "macro": float(np.nanmean(dfm))},
            "task3_flow": mf,
            "flow_conclusion_acc": float(np.mean(concl_f)),
            "flow_evidence_f1": mean(evid_f),
        })
    print(json.dumps(out, indent=2, ensure_ascii=False))
    suffix = f"_{args.tag}" if args.tag else ""
    (ROOT / "output" / f"local_eval_{args.mode}{suffix}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
