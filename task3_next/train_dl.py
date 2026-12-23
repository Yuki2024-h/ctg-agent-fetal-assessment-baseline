"""Fast GPU trainer for Task 3 single-window (20m) and teacher (30m) deep models.

Key features:
- Zero extra disk cache: builds 18-channel 2 Hz tensors ON GPU directly from raw 4 Hz FHR + Task 2 probs.
- Strict single-window inference (when mode='single').
- Mode='pair30' trains on exact 30-min (7200-pt) paired recordings to measure true ceiling & act as Teacher!
- Supports Knowledge Distillation from a saved 30-min Teacher (--teacher-logits)!
- Supports Multimodal Fusion with clinical tabular features (--use-tab)!
- Supports Mixup, Gaussian noise, baseline shift, amplitude jitter, cutout dropout, small time shift.
- Loss: BCEWithLogits + Smooth Pairwise Rank (AUROC) Loss + optional KD KL loss + label smoothing.
- FP16 AMP + AdamW + CosineAnnealing + Warmup + EMA weights!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from common import (
    CLINICAL_PATH,
    SEG_PATH,
    TRAIN_NPZ,
    WAVES_PATH,
    eval_report,
    find_best_threshold,
    get_group_kfold,
    get_split,
    load_meta,
)
from models_dl import build_model

OUT_DIR = Path("D:/codabench/task3_next/runs")


def gpu_build_channels(raw_fhr: torch.Tensor, seg_p: torch.Tensor | None, training: bool = False,
                       aug_level: float = 1.0) -> torch.Tensor:
    """raw_fhr: (B, T) float32 4Hz (with 0 or <50 or >210 as invalid); seg_p: (B, 3, T) float32.
    Returns (B, 18, T//2) float32 with zero cross-sample leakage.
    """
    B, T = raw_fhr.shape
    device = raw_fhr.device
    valid = torch.isfinite(raw_fhr) & (raw_fhr >= 50.0) & (raw_fhr <= 210.0)
    zero = (raw_fhr == 0.0).float()

    # Fast vectorized linear interpolation per row (GPU-friendly)
    # Use forward/backward fill fallback via masked cummax indices? Simpler:
    # Replace invalid with row mean first for baseline speed, or exact pre-filled tensor!
    # Actually we pre-fill missing once on CPU at load time and pass `filled` directly!
    # Here raw_fhr is already filled, and we pass valid/zero separately.
    raise NotImplementedError("Use GpuChannelizer")


def prefill_waves(waves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (filled_2hz, valid_2hz, zero_2hz) or 4hz arrays cleanly and fast.
    Returns float16 (N, T) at 4Hz? 26294*4800*2 = 252 MB! Fits trivially in RAM!
    """
    n, T = waves.shape
    filled = np.empty((n, T), dtype=np.float16)
    valid = np.empty((n, T), dtype=np.bool_)
    zero = np.empty((n, T), dtype=np.bool_)
    idx_all = np.arange(T)
    for i in range(n):
        w = waves[i]
        v = np.isfinite(w) & (w >= 50.0) & (w <= 210.0)
        z = (w == 0.0)
        valid[i] = v
        zero[i] = z
        if v.all():
            filled[i] = w.astype(np.float16)
        elif v.any():
            iv = np.flatnonzero(v)
            filled[i] = np.interp(idx_all, iv, w[iv]).astype(np.float16)
        else:
            filled[i] = np.float16(140.0)
    return filled, valid, zero


class GpuChannelizer(nn.Module):
    """Computes rich 18-channel 2 Hz representation on GPU from prefilled 4 Hz signals."""

    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, filled: torch.Tensor, valid: torch.Tensor, zero: torch.Tensor,
                seg: torch.Tensor | None, training: bool = False, aug: float = 1.0) -> torch.Tensor:
        # filled, valid, zero: (B, T), seg: (B, 3, T)
        x = filled.float()
        v = valid.float()
        z = zero.float()
        B, T = x.shape

        if training and aug > 0.0:
            # 1. Random small time shift (pad edge) — preserves early->late asymmetry!
            max_shift = int(120 * aug)  # up to +-30s
            if max_shift > 0:
                shifts = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device)
                # Vectorized gather with clamp
                base_idx = torch.arange(T, device=x.device).unsqueeze(0)
                idx = (base_idx + shifts.unsqueeze(1)).clamp(0, T - 1)
                x = torch.gather(x, 1, idx)
                v = torch.gather(v, 1, idx)
                z = torch.gather(z, 1, idx)
                if seg is not None:
                    idx3 = idx.unsqueeze(1).expand(-1, 3, -1)
                    seg = torch.gather(seg.float(), 2, idx3)
            # 2. Small baseline offset +-3 bpm (uniform)
            off = (torch.rand(B, 1, device=x.device) * 2.0 - 1.0) * (3.0 * aug)
            # 3. Small amplitude scaling around row mean +-6%
            mu_r = (x * v).sum(1, keepdim=True) / v.sum(1, keepdim=True).clamp(min=1.0)
            scale = 1.0 + (torch.rand(B, 1, device=x.device) * 2.0 - 1.0) * (0.06 * aug)
            x = (x - mu_r) * scale + mu_r + off
            # 4. Sensor Gaussian noise (0.35 bpm)
            x = x + torch.randn_like(x) * (0.35 * aug)
            # 5. Random dropout cutout burst (up to 6% of trace, prob 0.4)
            if aug >= 0.5:
                apply_cut = torch.rand(B, device=x.device) < 0.4
                cut_len = torch.randint(40, int(240 * aug) + 41, (B,), device=x.device)
                cut_st = torch.randint(0, T - 280, (B,), device=x.device)
                pos = torch.arange(T, device=x.device).unsqueeze(0)
                cut_m = apply_cut.unsqueeze(1) & (pos >= cut_st.unsqueeze(1)) & (pos < (cut_st + cut_len).unsqueeze(1))
                v = v.masked_fill(cut_m, 0.0)
                z = z.masked_fill(cut_m, 1.0)
                # Hold/flatten signal inside simulated cutout (no peeking!)
                x = torch.where(cut_m, mu_r.expand_as(x), x)
                if seg is not None:
                    # Slightly soften seg during cutout toward baseline [1,0,0]
                    seg = seg.float()
                    cm3 = cut_m.unsqueeze(1)
                    base_oh = torch.tensor([1.0, 0.0, 0.0], device=x.device).view(1, 3, 1)
                    seg = torch.where(cm3, base_oh.expand_as(seg), seg)
        elif seg is not None:
            seg = seg.float()

        # Single-window stats
        v_cnt = v.sum(1, keepdim=True).clamp(min=1.0)
        mu = (x * v).sum(1, keepdim=True) / v_cnt
        sd = (((x - mu) ** 2 * v).sum(1, keepdim=True) / v_cnt).sqrt().clamp(min=3.0)

        # O(T) box filter via cumsum (100x faster on GPU than avg_pool1d kernel=1201!)
        def box_mean(t: torch.Tensor, k: int) -> torch.Tensor:
            pad_l = k // 2
            pad_r = k - 1 - pad_l
            tp = F.pad(t.unsqueeze(1), (pad_l, pad_r), mode="replicate").squeeze(1)
            c = torch.cat([tp.new_zeros(B, 1), tp.cumsum(dim=1)], dim=1)
            return (c[:, k:] - c[:, :-k]) / float(k)

        p_slow = box_mean(x, 1201)
        w_q = ((x - p_slow).abs() < 12.0).float() * v
        q_num = box_mean(x * w_q, 1201)
        q_den = box_mean(w_q, 1201)
        base_slow = torch.where(q_den > 0.1, q_num / q_den.clamp(min=0.1), p_slow)

        p_fast = box_mean(x, 361)
        res_slow = x - base_slow
        res_fast = x - p_fast

        d1 = torch.cat([torch.zeros(B, 1, device=x.device), x[:, 1:] - x[:, :-1]], dim=1)
        d4 = torch.cat([torch.zeros(B, 4, device=x.device), x[:, 4:] - x[:, :-4]], dim=1)
        d16 = torch.cat([torch.zeros(B, 16, device=x.device), x[:, 16:] - x[:, :-16]], dim=1)

        dx = x - mu
        m15 = box_mean(dx, 60)
        v15 = box_mean(dx * dx, 60)
        s15 = (v15 - m15 * m15).clamp(min=0.0).sqrt()

        m60 = box_mean(dx, 240)
        v60 = box_mean(dx * dx, 240)
        s60 = (v60 - m60 * m60).clamp(min=0.0).sqrt()

        t_pos = torch.linspace(-1.0, 1.0, T, device=x.device).unsqueeze(0).expand(B, -1)

        chs = [
            (x - 140.0) / 20.0,
            (x - mu) / sd,
            res_slow / 15.0,
            res_fast / 15.0,
            torch.asinh(d1 / 1.5),
            torch.asinh(d4 / 3.0),
            torch.asinh(d16 / 6.0),
            torch.log1p(s15) - 1.5,
            torch.log1p(s60) - 1.8,
            v,
            z,
        ]
        if seg is not None:
            chs.extend([seg[:, 0], seg[:, 1], seg[:, 2]])
        else:
            z0 = torch.zeros_like(x)
            chs.extend([z0, z0, z0])
        chs.append(t_pos)
        out = torch.stack(chs, dim=1).clamp(-8.0, 8.0)  # (B, 15, T)

        # Downsample 4Hz -> 2Hz while keeping sharp dips/peaks/jumps!
        L2 = T // 2
        o2 = out[:, :, : L2 * 2].reshape(B, 15, L2, 2)
        mean_c = o2.mean(dim=-1)
        mean_c[:, 9] = o2[:, 9].amin(dim=-1)   # any missing
        mean_c[:, 10] = o2[:, 10].amax(dim=-1)  # any zero
        dip = o2[:, 2:3].amin(dim=-1)
        pk = o2[:, 2:3].amax(dim=-1)
        jmax = o2[:, 4:5].abs().amax(dim=-1)
        return torch.cat([mean_c, dip, pk, jmax], dim=1)  # (B, 18, T//2)


def pairwise_auc_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    pos = logits[labels > 0.5]
    neg = logits[labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(())
    # Subsample up to 64x64 pairs if large
    if pos.numel() > 64:
        pos = pos[torch.randperm(pos.numel(), device=logits.device)[:64]]
    if neg.numel() > 64:
        neg = neg[torch.randperm(neg.numel(), device=logits.device)[:64]]
    diff = pos.unsqueeze(1) - neg.unsqueeze(0) - margin
    return F.softplus(-diff).mean()


def load_tabular(mode: str, groups: np.ndarray, alignment: np.ndarray, tr_idx: np.ndarray):
    """Load combined clinical + existing handcrafted features, fit robust scaler on tr_idx only."""
    clin = np.load(CLINICAL_PATH)["X"].astype(np.float32)
    z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
    m339 = load_meta()["x339"]
    # Also include alignment-agnostic base features
    X_raw = np.hstack([clin, z213, m339])
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    if mode == "pair30":
        p_ord = np.lexsort((alignment, groups))
        X_p = X_raw[p_ord].reshape(-1, 2, X_raw.shape[1])
        X_raw = np.hstack([X_p[:, 0], X_p[:, 1]])
    # Robust scale using tr_idx ONLY
    med = np.median(X_raw[tr_idx], axis=0)
    q75 = np.percentile(X_raw[tr_idx], 75, axis=0)
    q25 = np.percentile(X_raw[tr_idx], 25, axis=0)
    iqr = np.maximum(q75 - q25, 1e-3)
    X_sc = np.clip((X_raw - med) / iqr, -8.0, 8.0).astype(np.float32)
    return X_sc


def train_one(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"=== Running arch={args.arch} mode={args.mode} seed={args.seed} tab={args.use_tab} "
          f"epochs={args.epochs} bs={args.bs} device={device} ===", flush=True)
    meta = load_meta()
    y_all, groups, align = meta["y"], meta["groups"], meta["alignment"]
    waves_raw = np.load(WAVES_PATH, mmap_mode="r")
    seg_raw = np.load(SEG_PATH, mmap_mode="r") if not args.no_seg else None

    if args.mode == "pair30":
        p_ord = np.lexsort((align, groups))
        gp = groups[p_ord].reshape(-1, 2)[:, 0]
        yp = y_all[p_ord].reshape(-1, 2)[:, 0]
        ap = np.ones(len(gp), dtype=np.float32)  # unified 30m
        # Build 7200-pt arrays (13147 x 7200 x 2B = 189 MB!)
        t0 = time.time()
        n_p = len(gp)
        w30 = np.empty((n_p, 7200), dtype=np.float32)
        s30 = np.empty((n_p, 3, 7200), dtype=np.float16) if seg_raw is not None else None
        for i in range(n_p):
            i0, i1 = p_ord[2 * i], p_ord[2 * i + 1]
            w30[i, :2400] = waves_raw[i0, :2400]
            w30[i, 2400:] = waves_raw[i1]
            if s30 is not None:
                s30[i, :, :2400] = seg_raw[i0, :, :2400].astype(np.float16)
                s30[i, :, 2400:4800] = (0.5 * (seg_raw[i0, :, 2400:] + seg_raw[i1, :, :2400])).astype(np.float16)
                s30[i, :, 4800:] = seg_raw[i1, :, 2400:].astype(np.float16)
        filled, valid, zero = prefill_waves(w30)
        seg_arr = s30
        y_arr, grp_arr, aln_arr = yp, gp, ap
        print(f"Assembled {n_p} 30-min pairs in {time.time()-t0:.1f}s", flush=True)
    else:
        t0 = time.time()
        filled, valid, zero = prefill_waves(np.asarray(waves_raw))
        seg_arr = np.asarray(seg_raw, dtype=np.float16) if seg_raw is not None else None
        y_arr, grp_arr, aln_arr = y_all, groups, align
        print(f"Prefilled {len(y_arr)} 20-min windows in {time.time()-t0:.1f}s", flush=True)

    # Split selection
    if args.fold >= 0:
        folds = get_group_kfold(grp_arr, n_splits=5, seed=77731)
        tr_idx, ca_idx = folds[args.fold]
        te_idx = ca_idx  # evaluate on val fold
    else:
        tr_idx, ca_idx, te_idx = get_split(grp_arr)

    tab_arr = load_tabular(args.mode, groups, align, tr_idx) if args.use_tab else None
    tab_dim = tab_arr.shape[1] if tab_arr is not None else 0

    # Optional Teacher logits for KD (in single mode)
    teacher_logit = None
    if args.teacher_logits and args.mode == "single":
        td = np.load(args.teacher_logits)
        # Expect pair-ordered (13147,) logits keyed by pair groups!
        t_map = dict(zip(td["groups"].tolist(), td["logits"].tolist()))
        teacher_logit = np.array([t_map[int(g)] for g in grp_arr], dtype=np.float32)
        print(f"Loaded teacher logits for KD: alpha={args.kd_alpha}, T={args.kd_temp}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_model(args.arch, in_ch=18, tab_dim=tab_dim).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,d} | tr={len(tr_idx)} ca={len(ca_idx)} te={len(te_idx)} tab_dim={tab_dim}", flush=True)

    channelizer = GpuChannelizer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = math.ceil(len(tr_idx) / args.bs)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = int(total_steps * 0.08)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(warmup_steps, 1)
        prog = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def make_batch(idxs: np.ndarray, training: bool):
        f_b = torch.from_numpy(filled[idxs]).to(device, non_blocking=True)
        v_b = torch.from_numpy(valid[idxs]).to(device, non_blocking=True)
        z_b = torch.from_numpy(zero[idxs]).to(device, non_blocking=True)
        s_b = torch.from_numpy(seg_arr[idxs]).to(device, non_blocking=True) if seg_arr is not None else None
        x_b = channelizer(f_b, v_b, z_b, s_b, training=training, aug=args.aug)
        t_b = torch.from_numpy(tab_arr[idxs]).to(device, non_blocking=True) if tab_arr is not None else None
        if training and t_b is not None:
            t_b = t_b + torch.randn_like(t_b) * 0.05
        return x_b, t_b

    @torch.inference_mode()
    def predict(net: nn.Module, idxs: np.ndarray) -> np.ndarray:
        net.eval()
        preds = []
        bs_ev = max(args.bs, 64)
        for s in range(0, len(idxs), bs_ev):
            bi = idxs[s : s + bs_ev]
            xb, tb = make_batch(bi, training=False)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = net(xb, tb)
            preds.append(logits.float().cpu().numpy())
        return np.concatenate(preds, axis=0)

    best_auc = -1.0
    best_ep = 0
    best_state = None
    best_ca = None
    stale = 0
    ema_decay = 0.992 if args.epochs >= 18 else 0.985
    rng = np.random.default_rng(args.seed)

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        loss_sum = 0.0
        for s in range(0, len(perm), args.bs):
            bi = perm[s : s + args.bs]
            if len(bi) < 4:
                continue
            xb, tb = make_batch(bi, training=True)
            yb = torch.from_numpy(y_arr[bi]).float().to(device)
            # Label smoothing
            yb_s = yb * (1.0 - args.ls) + 0.5 * args.ls
            t_soft = None
            if teacher_logit is not None:
                t_soft = torch.sigmoid(torch.from_numpy(teacher_logit[bi]).to(device) / args.kd_temp)

            # Mixup (applied carefully to continuous inputs + soft labels)
            if args.mixup > 0.0 and rng.random() < 0.5:
                lam = float(rng.beta(args.mixup, args.mixup))
                mp = torch.randperm(xb.size(0), device=device)
                xb = lam * xb + (1.0 - lam) * xb[mp]
                if tb is not None:
                    tb = lam * tb + (1.0 - lam) * tb[mp]
                yb_s = lam * yb_s + (1.0 - lam) * yb_s[mp]
                if t_soft is not None:
                    t_soft = lam * t_soft + (1.0 - lam) * t_soft[mp]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb, tb)
                loss_bce = F.binary_cross_entropy_with_logits(logits, yb_s)
                loss_rank = pairwise_auc_loss(logits, (yb_s > 0.5).float()) if args.rank_w > 0 else logits.new_zeros(())
                loss = loss_bce + args.rank_w * loss_rank
                if t_soft is not None:
                    loss_kd = F.binary_cross_entropy_with_logits(logits / args.kd_temp, t_soft) * (args.kd_temp ** 2)
                    loss = (1.0 - args.kd_alpha) * loss + args.kd_alpha * loss_kd
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.detach())

            # EMA update
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)

        # Evaluate raw & EMA every epoch
        ca_raw = predict(model, ca_idx)
        ca_ema = predict(ema_model, ca_idx)
        auc_raw = roc_auc_score(y_arr[ca_idx], ca_raw)
        auc_ema = roc_auc_score(y_arr[ca_idx], ca_ema)
        use_ema = (auc_ema >= auc_raw) and (ep >= 4)
        cur_auc = auc_ema if use_ema else auc_raw
        cur_pred = ca_ema if use_ema else ca_raw
        tag = ""
        if cur_auc > best_auc:
            best_auc = cur_auc
            best_ep = ep
            best_ca = cur_pred
            best_state = {k: v.cpu().clone() for k, v in (ema_model if use_ema else model).state_dict().items()}
            tag = " *BEST*"
            stale = 0
        else:
            stale += 1
        if ep == 1 or ep % 2 == 0 or tag:
            e_m = aln_arr[ca_idx] < 0
            l_m = aln_arr[ca_idx] > 0
            es = f" E={roc_auc_score(y_arr[ca_idx][e_m], cur_pred[e_m]):.4f}" if e_m.any() else ""
            ls_ = f" L={roc_auc_score(y_arr[ca_idx][l_m], cur_pred[l_m]):.4f}" if l_m.any() else ""
            print(
                f"  ep {ep:2d}/{args.epochs} [{time.time()-t_start:5.1f}s] loss={loss_sum/steps_per_ep:.4f} "
                f"raw={auc_raw:.5f} ema={auc_ema:.5f}{es}{ls_}{tag}",
                flush=True,
            )
        if stale >= 7 and ep >= 12:
            print(f"  Early stop at ep {ep} (best {best_ep}: {best_auc:.5f})", flush=True)
            break

    # Restore best & evaluate on cal + te
    model.load_state_dict(best_state)
    te_logits = predict(model, te_idx)
    thr = find_best_threshold(y_arr[ca_idx], expit(best_ca), metric="f1_nmcc")
    print(f"--- Best ep={best_ep} | cal_thr={thr:.3f} ---", flush=True)
    m_ca = eval_report(y_arr[ca_idx], expit(best_ca), aln_arr[ca_idx], label=f"{args.name} CAL@0.5", thr=0.5)
    m_te = eval_report(y_arr[te_idx], expit(te_logits), aln_arr[te_idx], label=f"{args.name} TE@0.5", thr=0.5)
    m_te_t = eval_report(y_arr[te_idx], expit(te_logits), aln_arr[te_idx], label=f"{args.name} TE@{thr:.2f}", thr=thr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "cal_idx": ca_idx,
        "test_idx": te_idx,
        "cal_logits": best_ca,
        "test_logits": te_logits,
        "cal_groups": grp_arr[ca_idx],
        "test_groups": grp_arr[te_idx],
        "thr": thr,
        "best_ep": best_ep,
    }
    if args.save_all_logits:
        all_logits = predict(model, np.arange(len(y_arr)))
        save_dict["all_logits"] = all_logits
        save_dict["all_groups"] = grp_arr
    np.savez(OUT_DIR / f"{args.name}.npz", **save_dict)
    torch.save({"state": best_state, "args": vars(args), "tab_dim": tab_dim}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}.json").write_text(
        json.dumps({"args": vars(args), "best_ep": best_ep, "thr": thr, "cal": m_ca, "test": m_te, "test_thr": m_te_t}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arch", choices=["resnet_gru", "fast_resnet_gru", "inception", "fast_inception", "convnext_tr", "spec2d", "patch_mlp_gru"], default="fast_resnet_gru")
    p.add_argument("--mode", choices=["single", "pair30"], default="single")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--wd", type=float, default=2e-2)
    p.add_argument("--aug", type=float, default=1.0)
    p.add_argument("--mixup", type=float, default=0.3)
    p.add_argument("--ls", type=float, default=0.03)
    p.add_argument("--rank-w", type=float, default=0.15)
    p.add_argument("--use-tab", action="store_true")
    p.add_argument("--no-seg", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--teacher-logits", default="")
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=1.5)
    p.add_argument("--save-all-logits", action="store_true")
    train_one(p.parse_args())
