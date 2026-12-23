"""High-capacity sequence models over the 60-bin (20s) official Task2+Task3-native+Task3-flow feature maps.

Trains FAST (~0.5-1.5s/epoch on GTX 1650 Ti!) directly on the FULL 1,024-channel (or selected layers)
60-step temporal sequence WITHOUT throwing away channels via 8-dim PCA!
Supports:
- Mode 'single': strictly single-window 20-min (60 steps)
- Mode 'pair30': exact 30-min paired 90-step sequence (averaging shared 30-step overlap)
- Optional clinical feature fusion (--use-tab)
- Optional phase-free vs phase-aware (--use-phase)
- Architectures: 'tcn_gru' (Multi-scale Conv1D + BiGRU + AttentiveStatsPool) and 'transformer' (Pre-LN Transformer + CLS + Stats)
- Heavy regularization: channel dropout, temporal cutout/masking, feature noise, Mixup, weight decay, EMA, Rank loss!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from common import (
    CLINICAL_PATH,
    PUB_PATH,
    TRAIN_NPZ,
    eval_report,
    find_best_threshold,
    get_group_kfold,
    get_split,
    load_meta,
)
from models_dl import AttentiveStatsPool, ResBlock1D
from train_dl import OUT_DIR, pairwise_auc_loss

sys.path.insert(0, "D:/codabench/team")
from task3.deep_maps import CUTS  # noqa: E402

MAPS_PATH = "D:/codabench/team/runs/task3/deep/maps.npy"


class MapSeqModel(nn.Module):
    def __init__(self, in_ch: int, tab_dim: int = 0, arch: str = "tcn_gru", dim: int = 192,
                 use_phase: bool = False, dropout: float = 0.35):
        super().__init__()
        self.use_phase = use_phase
        self.tab_dim = tab_dim
        self.in_drop = nn.Dropout1d(0.25)
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(inplace=True),
        )
        self.arch = arch
        if arch == "tcn_gru":
            self.conv = nn.Sequential(
                ResBlock1D(dim, dim, 5, dilation=1, dropout=0.20),
                ResBlock1D(dim, dim, 5, dilation=2, dropout=0.20),
                ResBlock1D(dim, dim, 3, dilation=4, dropout=0.20),
            )
            self.gru = nn.GRU(dim, dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
            self.norm = nn.LayerNorm(dim)
            self.pool = AttentiveStatsPool(dim, n_heads=4)
            p_dim = dim * 6
        else:
            self.conv = nn.Sequential(
                ResBlock1D(dim, dim, 3, dilation=1, dropout=0.18),
            )
            self.pos = nn.Parameter(torch.randn(1, 128, dim) * 0.02)
            self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=6, dim_feedforward=dim * 3,
                dropout=0.25, activation="gelu", batch_first=True, norm_first=True,
            )
            self.tr = nn.TransformerEncoder(layer, num_layers=3)
            self.norm = nn.LayerNorm(dim)
            self.pool = AttentiveStatsPool(dim, n_heads=4)
            p_dim = dim + dim * 6

        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim),
                nn.Dropout(0.35),
                nn.Linear(tab_dim, 192),
                nn.SiLU(inplace=True),
                nn.Dropout(0.30),
                nn.Linear(192, 96),
                nn.SiLU(inplace=True),
            )
            p_dim += 96
        if use_phase:
            p_dim += 1
        p_dim += 1  # official logit skip/input
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim),
            nn.Dropout(dropout),
            nn.Linear(p_dim, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )
        self.skip_alpha = nn.Parameter(torch.tensor(0.5))
        self.skip_phase = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, pub_l: torch.Tensor, phase: torch.Tensor | None = None,
                tab: torch.Tensor | None = None) -> torch.Tensor:
        h = self.in_proj(self.in_drop(x))
        if self.arch == "tcn_gru":
            h = self.conv(h)
            seq = h.transpose(1, 2)
            out, _ = self.gru(seq)
            seq = self.norm(seq + out)
            feat = self.pool(seq.transpose(1, 2))
        else:
            h = self.conv(h).transpose(1, 2)
            B, T, D = h.shape
            h = h + self.pos[:, :T]
            cls = self.cls.expand(B, -1, -1)
            h = self.norm(self.tr(torch.cat([cls, h], dim=1)))
            feat = torch.cat([h[:, 0], self.pool(h[:, 1:].transpose(1, 2))], dim=1)
        parts = [feat, pub_l.unsqueeze(1)]
        if self.use_phase and phase is not None:
            parts.append(phase.unsqueeze(1))
        if self.tab_dim > 0 and tab is not None:
            parts.append(self.tab_net(tab))
        res = self.head(torch.cat(parts, dim=1)).squeeze(-1)
        skip = self.skip_alpha * pub_l + (self.skip_phase * phase if (self.use_phase and phase is not None) else 0.0)
        return res + skip


def load_maps_selected(layers):
    raw = np.load(MAPS_PATH, mmap_mode="r")
    cols = np.concatenate([np.arange(CUTS[k], CUTS[k + 1]) for k in layers])
    # Load in chunks into float16 RAM (~1.5 GB max)
    out = np.empty((raw.shape[0], len(cols), 60), dtype=np.float16)
    for s in range(0, raw.shape[0], 1024):
        e = min(raw.shape[0], s + 1024)
        out[s:e] = raw[s:e][:, cols, :]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arch", choices=["tcn_gru", "transformer"], default="tcn_gru")
    p.add_argument("--mode", choices=["single", "pair30"], default="single")
    p.add_argument("--layers", default="all", choices=["all", "joint8", "risk"])
    p.add_argument("--use-tab", action="store_true")
    p.add_argument("--use-phase", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--wd", type=float, default=4e-2)
    p.add_argument("--mixup", type=float, default=0.35)
    p.add_argument("--ls", type=float, default=0.04)
    p.add_argument("--rank-w", type=float, default=0.20)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--teacher-logits", default="")
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=1.5)
    p.add_argument("--save-all-logits", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta = load_meta()
    y_all, groups, align = meta["y"], meta["groups"], meta["alignment"]
    pub_all = logit(np.clip(np.load(PUB_PATH).astype(np.float32), 1e-6, 1.0 - 1e-6))

    layer_map = {
        "all": tuple(range(19)),
        "joint8": (3, 4, 9, 11, 12, 15, 17, 18),
        "risk": (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18),
    }
    t0 = time.time()
    maps = load_maps_selected(layer_map[args.layers])
    print(f"Loaded maps {maps.shape} in {time.time()-t0:.1f}s", flush=True)

    if args.mode == "pair30":
        p_ord = np.lexsort((align, groups))
        gp = groups[p_ord].reshape(-1, 2)[:, 0]
        yp = y_all[p_ord].reshape(-1, 2)[:, 0]
        ap = np.ones(len(gp), dtype=np.float32)
        pub_p = pub_all[p_ord].reshape(-1, 2)
        pub_arr = (0.2 * pub_p[:, 0] + 0.8 * pub_p[:, 1]).astype(np.float32)
        m30 = np.empty((len(gp), maps.shape[1], 90), dtype=np.float16)
        for i in range(len(gp)):
            i0, i1 = p_ord[2 * i], p_ord[2 * i + 1]
            m30[i, :, :30] = maps[i0, :, :30]
            m30[i, :, 30:60] = ((maps[i0, :, 30:].astype(np.float32) + maps[i1, :, :30].astype(np.float32)) * 0.5).astype(np.float16)
            m30[i, :, 60:] = maps[i1, :, 30:]
        maps = m30
        y_arr, grp_arr, aln_arr = yp, gp, ap
    else:
        pub_arr = pub_all
        y_arr, grp_arr, aln_arr = y_all, groups, align

    if args.fold >= 0:
        tr, ca = get_group_kfold(grp_arr, 5, 77731)[args.fold]
        te = ca
    else:
        tr, ca, te = get_split(grp_arr)

    # Standardize channels per-channel using tr ONLY (in chunks to save RAM)
    mu = np.zeros(maps.shape[1], dtype=np.float64)
    sq = np.zeros(maps.shape[1], dtype=np.float64)
    cnt = 0
    for s in range(0, len(tr), 512):
        ch = maps[tr[s : s + 512]].astype(np.float32)
        mu += ch.sum(axis=(0, 2))
        sq += (ch * ch).sum(axis=(0, 2))
        cnt += ch.shape[0] * ch.shape[2]
    mu = (mu / cnt).astype(np.float32)[None, :, None]
    sd = np.maximum(np.sqrt(np.maximum(sq / cnt - mu.ravel() ** 2, 0.0)), 1e-3).astype(np.float32)[None, :, None]
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)

    tab_arr = None
    tab_dim = 0
    if args.use_tab:
        clin = np.load(CLINICAL_PATH)["X"].astype(np.float32)
        z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
        X_raw = np.nan_to_num(np.hstack([clin, z213, meta["x339"]]))
        if args.mode == "pair30":
            p_ord = np.lexsort((align, groups))
            Xp = X_raw[p_ord].reshape(-1, 2, X_raw.shape[1])
            X_raw = np.hstack([Xp[:, 0], Xp[:, 1]])
        med = np.median(X_raw[tr], axis=0)
        iqr = np.maximum(np.percentile(X_raw[tr], 75, axis=0) - np.percentile(X_raw[tr], 25, axis=0), 1e-3)
        tab_arr = np.clip((X_raw - med) / iqr, -8.0, 8.0).astype(np.float32)
        tab_dim = tab_arr.shape[1]

    teacher_logit = None
    if args.teacher_logits and args.mode == "single":
        td = np.load(args.teacher_logits)
        t_map = dict(zip(td["groups"].tolist(), td["logits"].tolist()))
        teacher_logit = np.array([t_map[int(g)] for g in grp_arr], dtype=np.float32)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = MapSeqModel(
        in_ch=maps.shape[1], tab_dim=tab_dim, arch=args.arch, dim=args.dim, use_phase=args.use_phase, dropout=0.42
    ).to(device)
    ema = copy.deepcopy(model).eval()
    print(f"Params: {sum(p.numel() for p in model.parameters()):,d} | tr={len(tr)} ca={len(ca)} te={len(te)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = math.ceil(len(tr) / args.bs)
    tot = steps * args.epochs
    warm = int(0.08 * tot)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(warm, 1) if s < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(tot - warm, 1))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def get_batch(idxs, training=False):
        xb = ((torch.from_numpy(maps[idxs]).to(device).float() - mu_t) / sd_t).clamp(-6.0, 6.0)
        if training:
            xb = xb + torch.randn_like(xb) * 0.08
            # Temporal patch masking (up to 6 bins)
            B, C, T = xb.shape
            if np.random.random() < 0.5:
                ml = int(np.random.randint(2, 7))
                st = torch.randint(0, T - ml, (B,), device=device)
                pos = torch.arange(T, device=device).unsqueeze(0)
                mask = (pos >= st.unsqueeze(1)) & (pos < (st + ml).unsqueeze(1))
                xb = xb.masked_fill(mask.unsqueeze(1), 0.0)
        pb = torch.from_numpy(pub_arr[idxs]).to(device)
        ph = torch.from_numpy(aln_arr[idxs]).to(device)
        tb = torch.from_numpy(tab_arr[idxs]).to(device) if tab_arr is not None else None
        if training and tb is not None:
            tb = tb + torch.randn_like(tb) * 0.08
        return xb, pb, ph, tb

    @torch.inference_mode()
    def predict(net, idxs):
        net.eval()
        out = []
        for s in range(0, len(idxs), 256):
            xb, pb, ph, tb = get_batch(idxs[s : s + 256], False)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out.append(net(xb, pb, ph, tb).float().cpu().numpy())
        return np.concatenate(out)

    rng = np.random.default_rng(args.seed)
    best_auc, best_ep, best_ca, best_state, stale = -1.0, 0, None, None, 0
    t_s = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        lsum = 0.0
        for s in range(0, len(perm), args.bs):
            bi = perm[s : s + args.bs]
            if len(bi) < 4:
                continue
            xb, pb, ph, tb = get_batch(bi, True)
            yb = torch.from_numpy(y_arr[bi]).float().to(device)
            yb_s = yb * (1.0 - args.ls) + 0.5 * args.ls
            t_soft = torch.sigmoid(torch.from_numpy(teacher_logit[bi]).to(device) / args.kd_temp) if teacher_logit is not None else None

            if args.mixup > 0 and rng.random() < 0.5:
                lam = float(rng.beta(args.mixup, args.mixup))
                mp = torch.randperm(xb.size(0), device=device)
                xb = lam * xb + (1 - lam) * xb[mp]
                pb = lam * pb + (1 - lam) * pb[mp]
                ph = lam * ph + (1 - lam) * ph[mp]
                if tb is not None:
                    tb = lam * tb + (1 - lam) * tb[mp]
                yb_s = lam * yb_s + (1 - lam) * yb_s[mp]
                if t_soft is not None:
                    t_soft = lam * t_soft + (1 - lam) * t_soft[mp]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb, pb, ph, tb)
                loss = F.binary_cross_entropy_with_logits(logits, yb_s)
                if args.rank_w > 0:
                    loss = loss + args.rank_w * pairwise_auc_loss(logits, (yb_s > 0.5).float())
                if t_soft is not None:
                    lkd = F.binary_cross_entropy_with_logits(logits / args.kd_temp, t_soft) * (args.kd_temp ** 2)
                    loss = (1 - args.kd_alpha) * loss + args.kd_alpha * lkd
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            lsum += float(loss.detach())

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(pm, alpha=0.015)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

        ca_r = predict(model, ca)
        ca_e = predict(ema, ca)
        ar, ae = roc_auc_score(y_arr[ca], ca_r), roc_auc_score(y_arr[ca], ca_e)
        use_e = (ae >= ar) and (ep >= 4)
        cur = ae if use_e else ar
        cp = ca_e if use_e else ca_r
        tag = ""
        if cur > best_auc:
            best_auc, best_ep, best_ca, stale = cur, ep, cp, 0
            best_state = {k: v.cpu().clone() for k, v in (ema if use_e else model).state_dict().items()}
            tag = " *BEST*"
        else:
            stale += 1
        if ep == 1 or ep % 2 == 0 or tag:
            em = aln_arr[ca] < 0
            lm = aln_arr[ca] > 0
            es = f" E={roc_auc_score(y_arr[ca][em], cp[em]):.4f}" if em.any() else ""
            ls_ = f" L={roc_auc_score(y_arr[ca][lm], cp[lm]):.4f}" if lm.any() else ""
            print(f"  ep {ep:2d}/{args.epochs} [{time.time()-t_s:5.1f}s] loss={lsum/steps:.4f} raw={ar:.5f} ema={ae:.5f}{es}{ls_}{tag}", flush=True)
        if stale >= 6 and ep >= 10:
            print(f"  Early stop at ep {ep} (best {best_ep}: {best_auc:.5f})", flush=True)
            break

    model.load_state_dict(best_state)
    te_l = predict(model, te)
    thr = find_best_threshold(y_arr[ca], expit(best_ca), "f1_nmcc")
    m_ca = eval_report(y_arr[ca], expit(best_ca), aln_arr[ca], f"{args.name} CAL@0.5", 0.5)
    m_te = eval_report(y_arr[te], expit(te_l), aln_arr[te], f"{args.name} TE@0.5", 0.5)
    m_tet = eval_report(y_arr[te], expit(te_l), aln_arr[te], f"{args.name} TE@{thr:.2f}", thr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save = {"cal_idx": ca, "test_idx": te, "cal_logits": best_ca, "test_logits": te_l, "groups": grp_arr[te], "thr": thr, "best_ep": best_ep}
    if args.save_all_logits:
        save["all_logits"] = predict(model, np.arange(len(y_arr)))
        save["all_groups"] = grp_arr
    np.savez(OUT_DIR / f"{args.name}.npz", **save)
    torch.save({"state": best_state, "args": vars(args), "tab_dim": tab_dim}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}.json").write_text(
        json.dumps({"args": vars(args), "best_ep": best_ep, "thr": thr, "cal": m_ca, "test": m_te, "test_thr": m_tet}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
