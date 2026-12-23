"""Fair, zero-leakage control: train the EXACT official Task3PatternFusedCNN (80K params)
from scratch on seed=18457 `tr` ONLY, and compare train vs cal vs test AUROC against
the released `task3_fused_native.pt` checkpoint!

This immediately measures:
1. True unseen-test performance of the official baseline architecture (without training overlap!).
2. How much of `task3_fused_native.pt`'s 0.83723 on `te` is in-sample training overlap vs genuine signal!
3. Also trains an IMPROVED raw-4Hz `Task3PatternFusedCNN+` (exact 4Hz + abs BPM + mask + AttentivePool + aug + mixup).
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "D:/codabench/official")
from ctg_baseline.models import build_task3_fused_model  # noqa: E402

from common import SEG_PATH, WAVES_PATH, eval_report, get_split, load_meta
from train_dl import OUT_DIR, prefill_waves


def run_exact_official(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)

    waves = np.asarray(np.load(WAVES_PATH, mmap_mode="r"))
    seg = np.asarray(np.load(SEG_PATH, mmap_mode="r"), dtype=np.float16)
    filled, valid, zero = prefill_waves(waves)

    # Precompute exact official standardized wave (B, 1, 4800) in float16
    w_std = np.empty_like(filled)
    for i in range(len(y)):
        x = filled[i].astype(np.float32)
        w_std[i] = ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float16)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.variant == "exact":
        model = build_task3_fused_model(input_channels_wave=1, input_channels_pattern=3, input_length=4800, dropout=0.5).to(device)
        # Remove final sigmoid so BCEWithLogits is numerically clean
        model.classifier = nn.Sequential(*list(model.classifier.children())[:-1]).to(device)
    else:
        # Variant 'rich4hz': EXACT 4Hz resolution, NO downsampling, NO z-score destruction!
        # Input wave channels (6, 4800): [abs_fhr, z_fhr, d1, d4, valid, zero] + seg (3, 4800)
        from models_dl import AttentiveStatsPool, ResBlock1D
        class Rich4HzOfficial(nn.Module):
            def __init__(self):
                super().__init__()
                self.wb1 = nn.Sequential(nn.Conv1d(6, 48, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(48), nn.SiLU(), nn.MaxPool1d(2))
                self.wb2 = nn.Sequential(ResBlock1D(48, 80, 7, stride=1, dilation=1, dropout=0.12), nn.MaxPool1d(2))
                self.wb3 = nn.Sequential(ResBlock1D(80, 128, 5, stride=1, dilation=2, dropout=0.15), nn.MaxPool1d(2))
                self.pb1 = nn.Sequential(nn.Conv1d(3, 32, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(32), nn.SiLU(), nn.MaxPool1d(2))
                self.pb2 = nn.Sequential(ResBlock1D(32, 64, 5, stride=1, dilation=1, dropout=0.12), nn.MaxPool1d(4))
                self.pool = AttentiveStatsPool(192, n_heads=4)
                self.head = nn.Sequential(
                    nn.LayerNorm(192 * 6 + 6), nn.Dropout(0.35),
                    nn.Linear(192 * 6 + 6, 128), nn.SiLU(),
                    nn.Dropout(0.30), nn.Linear(128, 1),
                )
            def forward(self, w_raw, s_in, ctx):
                w = self.wb3(self.wb2(self.wb1(w_raw)))
                p = self.pb2(self.pb1(s_in))
                if p.shape[-1] != w.shape[-1]:
                    p = F.interpolate(p, size=w.shape[-1], mode="linear", align_corners=False)
                f = self.pool(torch.cat([w, p], dim=1))
                return self.head(torch.cat([f, ctx], dim=1)).squeeze(-1)
        model = Rich4HzOfficial().to(device)

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = math.ceil(len(tr) / args.bs)
    tot = steps * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot, eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def make_inputs(bi, training=False):
        pb = torch.from_numpy(seg[bi]).to(device).float()
        if args.variant == "exact":
            wb = torch.from_numpy(w_std[bi]).to(device).float().unsqueeze(1)
            return wb, pb, None
        xf = torch.from_numpy(filled[bi]).to(device).float()
        vf = torch.from_numpy(valid[bi]).to(device).float()
        zf = torch.from_numpy(zero[bi]).to(device).float()
        if training:
            B, T = xf.shape
            sh = torch.randint(-120, 121, (B,), device=device)
            idx = (torch.arange(T, device=device).unsqueeze(0) + sh.unsqueeze(1)).clamp(0, T - 1)
            xf = torch.gather(xf, 1, idx)
            vf = torch.gather(vf, 1, idx)
            zf = torch.gather(zf, 1, idx)
            pb = torch.gather(pb, 2, idx.unsqueeze(1).expand(-1, 3, -1))
            mu = xf.mean(1, keepdim=True)
            xf = (xf - mu) * (1 + (torch.rand(B, 1, device=device) * 2 - 1) * 0.05) + mu + (torch.rand(B, 1, device=device) * 2 - 1) * 2.5 + torch.randn_like(xf) * 0.3
        mu = xf.mean(1, keepdim=True)
        sd = xf.std(1, unbiased=False, keepdim=True).clamp(min=2.0)
        d1 = torch.cat([torch.zeros_like(xf[:, :1]), xf[:, 1:] - xf[:, :-1]], dim=1)
        d4 = torch.cat([torch.zeros_like(xf[:, :4]), xf[:, 4:] - xf[:, :-4]], dim=1)
        wb = torch.stack([(xf - 140.0) / 20.0, (xf - mu) / sd, torch.asinh(d1 / 1.5), torch.asinh(d4 / 3.0), vf, zf], dim=1).clamp(-8, 8)
        ctx = torch.stack([
            (mu.squeeze(1) - 140) / 15, torch.log1p(sd.squeeze(1)) - 2.0,
            vf.mean(1), zf.mean(1),
            torch.log1p(xf[:, 2400:].std(1, unbiased=False)) - torch.log1p(xf[:, :2400].std(1, unbiased=False)),
            (xf[:, 2400:].mean(1) - xf[:, :2400].mean(1)) / 15.0,
        ], dim=1)
        return wb, pb, ctx

    @torch.inference_mode()
    def pred(net, idxs):
        net.eval()
        out = []
        for s in range(0, len(idxs), 128):
            wb, pb, ctx = make_inputs(idxs[s:s+128], False)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                z = net(wb, pb) if args.variant == "exact" else net(wb, pb, ctx)
            out.append(z.float().reshape(-1).cpu().numpy())
        return np.concatenate(out)

    rng = np.random.default_rng(args.seed)
    best_auc, best_ep, best_state, best_ca = -1.0, 0, None, None
    t0 = time.time()
    print(f"=== Scratch {args.variant} (seed={args.seed}) params={sum(p.numel() for p in model.parameters()):,d} ===", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), args.bs):
            bi = perm[s:s+args.bs]
            if len(bi) < 4:
                continue
            wb, pb, ctx = make_inputs(bi, True)
            yb = torch.from_numpy(y[bi]).float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                z = model(wb, pb).reshape(-1) if args.variant == "exact" else model(wb, pb, ctx)
                loss = F.binary_cross_entropy_with_logits(z, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.99).add_(pm, alpha=0.01)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        tr_p = pred(model, tr[:4000])
        ca_p = pred(ema if ep >= 4 else model, ca)
        atr = roc_auc_score(y[tr[:4000]], tr_p)
        aca = roc_auc_score(y[ca], ca_p)
        tag = ""
        if aca > best_auc:
            best_auc, best_ep, best_ca = aca, ep, ca_p
            best_state = {k: v.cpu().clone() for k, v in (ema if ep >= 4 else model).state_dict().items()}
            tag = " *BEST*"
        if ep == 1 or ep % 2 == 0 or tag:
            print(f"  ep {ep:2d}/{args.epochs} [{time.time()-t0:5.1f}s] tr4k={atr:.5f} cal={aca:.5f}{tag}", flush=True)

    model.load_state_dict(best_state)
    tr_full = pred(model, tr)
    te_p = pred(model, te)
    print(f"--- Best ep={best_ep} | TR={roc_auc_score(y[tr], tr_full):.5f} CAL={best_auc:.5f} TE={roc_auc_score(y[te], te_p):.5f} ---", flush=True)
    eval_report(y[te], expit(te_p), a[te], f"scratch_{args.variant} TE")
    np.savez(OUT_DIR / f"scratch_{args.variant}_s{args.seed}.npz", cal_idx=ca, test_idx=te, cal_logits=best_ca, test_logits=te_p, tr_auc=roc_auc_score(y[tr], tr_full))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["exact", "rich4hz"], default="exact")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    run_exact_official(p.parse_args())
