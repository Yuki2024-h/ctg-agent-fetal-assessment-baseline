# -*- coding: utf-8 -*-
"""Task2 训练脚本 v3: 多尺度估计基线通道.

v2: 单尺度 (600s) 估计基线双通道.
v3: 通道 = FHR + 每个尺度一个中值滤波基线通道, 尺度由 --baseline-scales 指定.
用法:
  python task2-training/scripts/train_task2_v3.py --smoke --baseline-scales 600,120
  python task2-training/scripts/train_task2_v3.py --baseline-scales 600,120 --out output/task2_run_600_120
  python task2-training/scripts/train_task2_v3.py --baseline-scales ""            # 单通道 FHR
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ctg_baseline.models.task2 import CombinedSegmentationLoss, build_task2_model

# 原始 accAndDec {-1,0,1} -> softmax 通道 {2,0,1}; 与 INDEX_TO_LABEL=(0,1,-1) 对应
LABEL_LUT = np.array([2, 0, 1], dtype=np.int8)  # 下标 = 原始值 + 1
FHR_MIN, FHR_MAX, FHR_POINTS = 50, 210, 4800


def fill_fhr(values):
    # 与 ctg_baseline.tools.fill_fhr 同逻辑; 内联避免训练端依赖 scipy/pywt
    fhr = np.asarray(values, dtype=np.float32).copy()
    valid = np.isfinite(fhr) & (fhr >= FHR_MIN) & (fhr <= FHR_MAX)
    if not valid.any():
        return np.full(FHR_POINTS, 140.0, dtype=np.float32), 1.0
    index = np.arange(len(fhr))
    fhr[~valid] = np.interp(index[~valid], index[valid], fhr[valid])
    if len(fhr) != FHR_POINTS:
        fhr = np.interp(np.linspace(0, 1, FHR_POINTS), np.linspace(0, 1, len(fhr)), fhr).astype(np.float32)
    return fhr, 1.0 - float(valid.mean())


def estimate_baseline(fhr, window_sec=600):
    # 与 ctg_baseline.signal_processing.detect_baseline 同参: window_sec*4+1 点中值滤波
    # fhr 中 0/越界视为缺失; 整条录音估计后按窗口切片
    from scipy.ndimage import median_filter
    x = np.asarray(fhr, dtype=np.float32).copy()
    valid = np.isfinite(x) & (x >= FHR_MIN) & (x <= FHR_MAX)
    if not valid.any():
        return np.full(len(x), 140.0, dtype=np.float32)
    x[~valid] = np.nan
    x = np.where(np.isnan(x), np.nanmedian(x), x)
    return median_filter(x, size=window_sec * 4 + 1)


class WindowDataset(Dataset):
    def __init__(self, windows, recordings, scales):
        self.windows = windows
        self.recordings = recordings
        self.scales = scales

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        path, start, end = self.windows[i]
        fhr, baselines, labels = self.recordings[path]
        fhr_w, _ = fill_fhr(fhr[start:end])
        chans = [np.clip((fhr_w - 110.0) / 50.0, -1.2, 2.0)]
        for b in baselines:
            b_w, _ = fill_fhr(b[start:end])
            chans.append(np.clip((b_w - 140.0) / 20.0, -1.2, 2.0))
        x = np.stack(chans)
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(labels[start:end].astype(np.int64))


def read_windows(manifest):
    windows = []
    with open(manifest, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            start, end = int(r["window_start_sample"]), int(r["window_end_sample"])
            assert end - start == 4800, f"{r['record_id']}: window length {end - start} != 4800"
            windows.append((r["fhr_path"], start, end))
    return windows


def load_recordings(data_root, paths, scales, baseline_source="estimate"):
    recs = {}
    for p in paths:
        # 数据有两种列格式 (3 列 / 多一列 toco), 必须按表头名取列
        fpath = data_root / p
        with open(fpath, encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        col = {name: i for i, name in enumerate(header)}
        assert "fhr" in col and "baseline" in col and "accAndDec" in col, (p, header)
        arr = np.loadtxt(fpath, delimiter=",", skiprows=1, dtype=np.float32,
                         usecols=(col["fhr"], col["baseline"], col["accAndDec"]))
        fhr = arr[:, 0].copy()
        if baseline_source == "estimate":
            baselines = [estimate_baseline(fhr, s) for s in scales]
        else:
            baselines = [arr[:, 1].copy() for _ in scales]
        recs[p] = (fhr, baselines, LABEL_LUT[arr[:, 2].astype(np.int32) + 1])
    return recs


def split_groups(windows, val_frac, seed):
    # 同一录音的所有窗口必须同侧, 否则信息泄漏
    paths = sorted({w[0] for w in windows})
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)
    n_val = max(1, int(round(len(paths) * val_frac)))
    val_paths = set(paths[:n_val])
    train = [w for w in windows if w[0] not in val_paths]
    val = [w for w in windows if w[0] in val_paths]
    return train, val, len(paths) - n_val, n_val


def dice_from_confusion(inter, pred_sum, ref_sum):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pred_sum + ref_sum > 0, 2 * inter / (pred_sum + ref_sum), np.nan)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    inter = np.zeros(3)
    pred_sum = np.zeros(3)
    ref_sum = np.zeros(3)
    loss_sum, n = 0.0, 0
    criterion = CombinedSegmentationLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            probs = model(x)
        probs = probs.float()
        loss_sum += criterion(probs, F.one_hot(y, 3).permute(0, 2, 1).float()).item() * len(x)
        n += len(x)
        pred = probs.argmax(1)
        for c in range(3):
            inter[c] += ((pred == c) & (y == c)).sum().item()
            pred_sum[c] += (pred == c).sum().item()
            ref_sum[c] += (y == c).sum().item()
    dice = dice_from_confusion(inter, pred_sum, ref_sum)
    return loss_sum / max(n, 1), dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data"),
                    help="data/ 目录; manifest 中的 fhr_path 相对此目录")
    ap.add_argument("--out", default=str(ROOT / "output" / "task2_run"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--baseline-scales", default="600",
                    help="逗号分隔的中值滤波窗口秒数, 每个尺度一个基线通道; 空串=单通道 FHR")
    ap.add_argument("--baseline-source", choices=("column", "estimate"), default="estimate",
                    help="estimate=从 FHR 估计(可部署); column=CSV 标注基线(仅单尺度上限探测)")
    ap.add_argument("--smoke", action="store_true", help="8 个录音、1 epoch")
    ap.add_argument("--resume", action="store_true", help="从 out/last.pt 续训")
    args = ap.parse_args()

    scales = [int(s) for s in (t.strip() for t in args.baseline_scales.split(",")) if s]
    assert scales or args.baseline_source == "estimate", "空的 baseline-scales 只能配 estimate"
    if args.baseline_source == "column":
        assert len(scales) <= 1, "column 基线只有一列, 不支持多尺度"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} scales={scales} source={args.baseline_source}", flush=True)

    data_root = Path(args.data_root)
    windows = read_windows(ROOT / "data/task2/manifests/train_windows.csv")
    train_w, val_w, n_tr, n_va = split_groups(windows, args.val_frac, args.seed)
    if args.smoke:
        # 训练/验证两侧各取几个录音, 保证验证集非空
        tr_paths = sorted({w[0] for w in train_w})[:6]
        va_paths = sorted({w[0] for w in val_w})[:2]
        keep = set(tr_paths + va_paths)
        train_w = [w for w in train_w if w[0] in keep]
        val_w = [w for w in val_w if w[0] in keep]
        args.epochs = 1
        n_tr, n_va = len(tr_paths), len(va_paths)
        print("smoke:", len(train_w), "train /", len(val_w), "val windows", flush=True)
    print(f"groups: {n_tr} train / {n_va} val; windows: {len(train_w)} / {len(val_w)}", flush=True)

    paths = sorted({w[0] for w in train_w + val_w})
    print(f"loading {len(paths)} recordings ...", flush=True)
    recs = load_recordings(data_root, paths, scales, args.baseline_source)

    in_channels = 1 + len(scales)
    model = build_task2_model(in_channels=in_channels).to(device)
    criterion = CombinedSegmentationLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    ds_tr = WindowDataset(train_w, recs, scales)
    ds_va = WindowDataset(val_w, recs, scales)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    start_epoch, best = 0, -np.inf
    if args.resume and (out_dir / "last.pt").is_file():
        ckpt = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best = ckpt.get("val_macro_dice", best)
        print(f"resume from epoch {start_epoch}", flush=True)

    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    log_path = out_dir / "train_log.csv"
    if not log_path.is_file():
        log_path.write_text("epoch,time_s,train_loss,val_loss,dice_baseline,dice_accel,dice_decel,dice_macro\n",
                            encoding="utf-8")

    arch = {"in_channels": in_channels, "num_classes": 3, "filters": [16, 32, 64, 128], "scales": scales}
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                probs = model(x)
            loss = criterion(probs.float(), F.one_hot(y, 3).permute(0, 2, 1).float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(x)
            n += len(x)

        val_loss, dice = evaluate(model, dl_va, device)
        macro = float(np.nanmean(dice))
        row = f"{epoch},{time.time() - t0:.1f},{loss_sum / max(n, 1):.4f},{val_loss:.4f}," \
              f"{dice[0]:.4f},{dice[1]:.4f},{dice[2]:.4f},{macro:.4f}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(row)
        print(f"epoch {epoch}: {row.strip()}", flush=True)

        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "epoch": epoch, "val_macro_dice": macro, "arch": arch}, out_dir / "last.pt")
        if np.isfinite(macro) and macro > best:
            best = macro
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_macro_dice": macro, "arch": arch}, out_dir / "best.pt")
            print(f"  best -> {best:.4f}", flush=True)

    print(f"done. best val macro dice = {best:.4f}, checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
