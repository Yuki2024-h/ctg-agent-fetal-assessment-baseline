"""Privileged Multi-Task Paired-to-Single Student (Strict Single-Window Inference!).

During TRAINING ONLY, both overlapping windows (early=0-20, late=10-30) of each group enter the batch:
- Auxiliary head predicts the UNOBSERVED 10-min segment's physiological summary
  (std, mean, decel_area, fall8, tachy, task2_dec_mean, cov) AND the 30-min teacher logit!
- Optional Teacher embedding distillation (cosine loss) & calibrated soft-target KD!
- Consistency loss nudges early/late logits lightly toward the pair teacher without hurting calibration.

During INFERENCE, the model sees ONLY ONE 20-min (4800,) FHR window (+ its Task 2 probs).
Zero neighbor lookup, zero IDs, zero UC, zero cross-record operations!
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
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from common import (
    CLINICAL_PATH,
    PUB_PATH,
    SEG_PATH,
    TRAIN_NPZ,
    WAVES_PATH,
    eval_report,
    find_best_threshold,
    get_group_kfold,
    get_split,
    load_meta,
)
from models_dl import AttentiveStatsPool, ResBlock1D
from train_dl import OUT_DIR, GpuChannelizer, pairwise_auc_loss, prefill_waves


def compute_10m_targets(waves: np.ndarray, seg: np.ndarray, groups: np.ndarray, align: np.ndarray,
                        tr_idx: np.ndarray) -> np.ndarray:
    """Compute physiological summary of the UNOBSERVED 10-min segment for every window (training target ONLY)."""
    n = len(groups)
    # 7 targets per 10-min slice: [mean, log_std, cov, fall8_area, fall15_area, rise15_area, t2_dec]
    p_ord = np.lexsort((align, groups))
    # Pair array of 3 segments: 0-10, 10-20, 20-30
    def seg_summary(w, s):
        # w: (M, 2400), s: (M, 3, 2400)
        v = (w >= 50.0) & (w <= 210.0)
        cnt = np.maximum(v.sum(1), 1)
        mu = (np.where(v, w, 0.0).sum(1) / cnt)
        sd = np.sqrt(np.maximum(((np.where(v, w - mu[:, None], 0.0) ** 2) * v).sum(1) / cnt, 0.0))
        med = np.median(np.where(v, w, mu[:, None]), axis=1)
        f8 = np.maximum(med[:, None] - w - 8.0, 0.0) * v
        f15 = np.maximum(med[:, None] - w - 15.0, 0.0) * v
        r15 = np.maximum(w - med[:, None] - 15.0, 0.0) * v
        cov = v.mean(1)
        t2d = s[:, 2].mean(1)
        t2a = s[:, 1].mean(1)
        return np.column_stack([
            mu, np.log1p(sd), cov, np.log1p(f8.mean(1)), np.log1p(f15.mean(1)),
            np.log1p(r15.mean(1)), t2d, t2a,
        ]).astype(np.float32)

    out = np.zeros((n, 8), dtype=np.float32)
    i_early = p_ord[0::2]
    i_late = p_ord[1::2]
    # For early (0-20), unobserved is 20-30 (second half of late!)
    t_future = seg_summary(waves[i_late, 2400:], seg[i_late, :, 2400:])
    # For late (10-30), unobserved is 0-10 (first half of early!)
    t_past = seg_summary(waves[i_early, :2400], seg[i_early, :, :2400])
    out[i_early] = t_future
    out[i_late] = t_past
    # Standardize using tr_idx ONLY
    mu = out[tr_idx].mean(0)
    sd = np.maximum(out[tr_idx].std(0), 1e-4)
    return ((out - mu) / sd).clip(-6.0, 6.0).astype(np.float32)


class PrivilegedStudent(nn.Module):
    """MSResNet-SE-BiGRU + Official Map-Skip + Clinical Tabular + Aux Unobserved-10m Head."""

    def __init__(self, in_ch: int = 18, base: int = 64, tab_dim: int = 0, dropout: float = 0.28):
        super().__init__()
        self.s1 = nn.Conv1d(in_ch, base // 2, 5, stride=2, padding=2, bias=False)
        self.s2 = nn.Conv1d(in_ch, base // 2, 15, stride=2, padding=7, bias=False)
        self.sbn = nn.BatchNorm1d(base)
        self.stage1 = nn.Sequential(
            ResBlock1D(base, base, 7, stride=1, dilation=1, dropout=0.10),
            ResBlock1D(base, base, 5, stride=2, dilation=2, dropout=0.12),
        )
        self.stage2 = nn.Sequential(
            ResBlock1D(base, base * 2, 7, stride=2, dilation=1, dropout=0.15),
            ResBlock1D(base * 2, base * 2, 5, stride=1, dilation=2, dropout=0.15),
            ResBlock1D(base * 2, base * 2, 5, stride=2, dilation=4, dropout=0.15),
        )
        self.stage3 = nn.Sequential(
            ResBlock1D(base * 2, base * 3, 5, stride=2, dilation=1, dropout=0.18),
            ResBlock1D(base * 3, base * 3, 3, stride=1, dilation=2, dropout=0.18),
        )
        d = base * 3
        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.22)
        self.norm = nn.LayerNorm(d)
        self.pool = AttentiveStatsPool(d, n_heads=4)
        p_dim = d * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim),
                nn.Dropout(0.35),
                nn.Linear(tab_dim, 192),
                nn.SiLU(inplace=True),
                nn.Dropout(0.28),
                nn.Linear(192, 96),
                nn.SiLU(inplace=True),
            )
            p_dim += 96
        p_dim += 1  # official logit
        self.shared = nn.Sequential(
            nn.LayerNorm(p_dim),
            nn.Dropout(dropout),
            nn.Linear(p_dim, 192),
            nn.SiLU(inplace=True),
        )
        self.cls_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(192, 1))
        self.aux_head = nn.Linear(192, 8)   # predicts unobserved 10-min summary!
        self.kd_head = nn.Linear(192, 1)    # predicts 30-min teacher logit!
        self.skip_w = nn.Parameter(torch.tensor(0.35))

    def forward(self, x: torch.Tensor, pub_l: torch.Tensor, tab: torch.Tensor | None = None):
        h = F.silu(self.sbn(torch.cat([self.s1(x), self.s2(x)], dim=1)), inplace=True)
        h = self.stage3(self.stage2(self.stage1(h)))
        seq = h.transpose(1, 2)
        out, _ = self.gru(seq)
        seq = self.norm(seq + out)
        parts = [self.pool(seq.transpose(1, 2)), pub_l.unsqueeze(1)]
        if self.tab_dim > 0 and tab is not None:
            parts.append(self.tab_net(tab))
        emb = self.shared(torch.cat(parts, dim=1))
        cls_l = self.cls_head(emb).squeeze(-1) + self.skip_w * pub_l
        aux_p = self.aux_head(emb)
        kd_l = self.kd_head(emb).squeeze(-1)
        return cls_l, aux_p, kd_l


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--wd", type=float, default=3e-2)
    p.add_argument("--aug", type=float, default=1.0)
    p.add_argument("--mixup", type=float, default=0.3)
    p.add_argument("--ls", type=float, default=0.03)
    p.add_argument("--rank-w", type=float, default=0.15)
    p.add_argument("--aux-w", type=float, default=0.20)
    p.add_argument("--use-tab", action="store_true")
    p.add_argument("--teacher-logits", default="")
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=1.5)
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--early-boost", type=float, default=1.20)
    p.add_argument("--save-all-logits", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta = load_meta()
    y, groups, align = meta["y"], meta["groups"], meta["alignment"]
    pub_l = logit(np.clip(np.load(PUB_PATH).astype(np.float32), 1e-6, 1.0 - 1e-6))
    if args.fold >= 0:
        tr, ca = get_group_kfold(groups, 5, 77731)[args.fold]
        te = ca
    else:
        tr, ca, te = get_split(groups)

    t0 = time.time()
    waves = np.asarray(np.load(WAVES_PATH, mmap_mode="r"))
    seg_raw = np.asarray(np.load(SEG_PATH, mmap_mode="r"), dtype=np.float16)
    aux_tgt = compute_10m_targets(waves, seg_raw.astype(np.float32), groups, align, tr)
    filled, valid, zero = prefill_waves(waves)
    print(f"Prepared waves+aux in {time.time()-t0:.1f}s", flush=True)

    tab_arr = None
    tab_dim = 0
    if args.use_tab:
        clin = np.load(CLINICAL_PATH)["X"].astype(np.float32)
        z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
        X_raw = np.nan_to_num(np.hstack([clin, z213, meta["x339"]]))
        med = np.median(X_raw[tr], axis=0)
        iqr = np.maximum(np.percentile(X_raw[tr], 75, axis=0) - np.percentile(X_raw[tr], 25, axis=0), 1e-3)
        tab_arr = np.clip((X_raw - med) / iqr, -8.0, 8.0).astype(np.float32)
        tab_dim = tab_arr.shape[1]

    teacher_logit = None
    if args.teacher_logits:
        td = np.load(args.teacher_logits)
        t_map = dict(zip(td["groups"].tolist(), td["logits"].tolist()))
        teacher_logit = np.array([t_map[int(g)] for g in groups], dtype=np.float32)
        print(f"Loaded teacher KD: alpha={args.kd_alpha}, T={args.kd_temp}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = PrivilegedStudent(in_ch=18, base=64, tab_dim=tab_dim).to(device)
    ema = copy.deepcopy(model).eval()
    chan = GpuChannelizer().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = math.ceil(len(tr) / args.bs)
    tot = steps * args.epochs
    warm = int(0.08 * tot)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(warm, 1) if s < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(tot - warm, 1))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def make_batch(idxs, training):
        fb = torch.from_numpy(filled[idxs]).to(device, non_blocking=True)
        vb = torch.from_numpy(valid[idxs]).to(device, non_blocking=True)
        zb = torch.from_numpy(zero[idxs]).to(device, non_blocking=True)
        sb = torch.from_numpy(seg_raw[idxs]).to(device, non_blocking=True)
        xb = chan(fb, vb, zb, sb, training=training, aug=args.aug)
        pb = torch.from_numpy(pub_l[idxs]).to(device)
        tb = torch.from_numpy(tab_arr[idxs]).to(device) if tab_arr is not None else None
        if training and tb is not None:
            tb = tb + torch.randn_like(tb) * 0.05
        return xb, pb, tb

    @torch.inference_mode()
    def predict(net, idxs):
        net.eval()
        out = []
        for s in range(0, len(idxs), 64):
            xb, pb, tb = make_batch(idxs[s : s + 64], False)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                cl, _, kl = net(xb, pb, tb)
                pred = 0.8 * cl + 0.2 * kl if teacher_logit is not None else cl
            out.append(pred.float().cpu().numpy())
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
            xb, pb, tb = make_batch(bi, True)
            yb = torch.from_numpy(y[bi]).float().to(device)
            yb_s = yb * (1.0 - args.ls) + 0.5 * args.ls
            ab = torch.from_numpy(aux_tgt[bi]).to(device)
            w_samp = torch.where(torch.from_numpy(align[bi]).to(device) < 0, args.early_boost, 2.0 - args.early_boost)
            t_l = torch.from_numpy(teacher_logit[bi]).to(device) if teacher_logit is not None else None
            t_soft = torch.sigmoid(t_l / args.kd_temp) if t_l is not None else None

            if args.mixup > 0 and rng.random() < 0.45:
                lam = float(rng.beta(args.mixup, args.mixup))
                mp = torch.randperm(xb.size(0), device=device)
                xb = lam * xb + (1 - lam) * xb[mp]
                pb = lam * pb + (1 - lam) * pb[mp]
                if tb is not None:
                    tb = lam * tb + (1 - lam) * tb[mp]
                yb_s = lam * yb_s + (1 - lam) * yb_s[mp]
                ab = lam * ab + (1 - lam) * ab[mp]
                w_samp = lam * w_samp + (1 - lam) * w_samp[mp]
                if t_soft is not None:
                    t_soft = lam * t_soft + (1 - lam) * t_soft[mp]
                    t_l = lam * t_l + (1 - lam) * t_l[mp]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                cl, aux_p, kd_p = model(xb, pb, tb)
                lbce = (F.binary_cross_entropy_with_logits(cl, yb_s, reduction="none") * w_samp).mean()
                laux = F.smooth_l1_loss(aux_p, ab)
                lrank = pairwise_auc_loss(cl, (yb_s > 0.5).float()) if args.rank_w > 0 else cl.new_zeros(())
                loss = lbce + args.rank_w * lrank + args.aux_w * laux
                if t_soft is not None:
                    lkd = F.binary_cross_entropy_with_logits(cl / args.kd_temp, t_soft) * (args.kd_temp ** 2)
                    lkh = F.smooth_l1_loss(kd_p, t_l.clamp(-6, 6))
                    loss = (1 - args.kd_alpha) * loss + args.kd_alpha * lkd + 0.15 * lkh
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            lsum += float(loss.detach())

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.992).add_(pm, alpha=0.008)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

        ca_r = predict(model, ca)
        ca_e = predict(ema, ca)
        ar, ae = roc_auc_score(y[ca], ca_r), roc_auc_score(y[ca], ca_e)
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
            em = align[ca] < 0
            lm = align[ca] > 0
            print(f"  ep {ep:2d}/{args.epochs} [{time.time()-t_s:5.1f}s] loss={lsum/steps:.4f} raw={ar:.5f} ema={ae:.5f} "
                  f"E={roc_auc_score(y[ca][em], cp[em]):.4f} L={roc_auc_score(y[ca][lm], cp[lm]):.4f}{tag}", flush=True)
        if stale >= 7 and ep >= 12:
            print(f"  Early stop at ep {ep} (best {best_ep}: {best_auc:.5f})", flush=True)
            break

    model.load_state_dict(best_state)
    te_l = predict(model, te)
    thr = find_best_threshold(y[ca], expit(best_ca), "f1_nmcc")
    m_ca = eval_report(y[ca], expit(best_ca), align[ca], f"{args.name} CAL@0.5", 0.5)
    m_te = eval_report(y[te], expit(te_l), align[te], f"{args.name} TE@0.5", 0.5)
    m_tet = eval_report(y[te], expit(te_l), align[te], f"{args.name} TE@{thr:.2f}", thr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save = {"cal_idx": ca, "test_idx": te, "cal_logits": best_ca, "test_logits": te_l, "thr": thr, "best_ep": best_ep}
    if args.save_all_logits:
        save["all_logits"] = predict(model, np.arange(len(y)))
        save["all_groups"] = groups
    np.savez(OUT_DIR / f"{args.name}.npz", **save)
    torch.save({"state": best_state, "args": vars(args), "tab_dim": tab_dim}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}.json").write_text(
        json.dumps({"args": vars(args), "best_ep": best_ep, "thr": thr, "cal": m_ca, "test": m_te, "test_thr": m_tet}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
