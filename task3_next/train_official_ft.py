"""End-to-End Fine-Tuning of Official Task 2 + Task 3 (native + flow) + Raw-FHR Residual!

Unlike V1-V10 (which froze all official conv weights and pooled to 60 bins), this script:
1. Loads the actual pretrained weights of task2_light_unet.pt, task3_fused_native.pt, and task3_fused_flow.pt.
2. Fine-tunes BOTH Task 3 classifiers end-to-end (plus optional Task 2 unfrozen at very small LR!).
3. Preserves temporal progression (AttentiveStatsPool + early/late half diff) INSTEAD of GlobalAveragePool1d!
4. Injects the missing information official baseline threw away: absolute FHR mean/std/quantiles,
   missingness/zero fraction, and local baseline residual cues!
5. Trains with modern regularization: augmentation, Mixup, smooth AUC rank loss, label smoothing, EMA, AMP!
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
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "D:/codabench/official")
from ctg_baseline.models import build_task2_model, build_task3_fused_model  # noqa: E402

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
from models_dl import AttentiveStatsPool
from train_dl import OUT_DIR, pairwise_auc_loss, prefill_waves

T2_CKPT = "D:/codabench/official/checkpoints/task2_light_unet.pt"
T3N_CKPT = "D:/codabench/official/checkpoints/task3_fused_native.pt"
T3F_CKPT = "D:/codabench/official/checkpoints/task3_fused_flow.pt"


def _load_ckpt(model: nn.Module, path: str) -> None:
    st = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(st.get("model", st) if isinstance(st, dict) else st)


class DualOfficialEndToEnd(nn.Module):
    """Joint fine-tuned Task3-native + Task3-flow + Task2-encoder + Temporal/Global-Stats head."""

    def __init__(self, unfreeze_t2: bool = False, use_tab: bool = False, tab_dim: int = 0, dropout: float = 0.35):
        super().__init__()
        self.t2 = build_task2_model()
        _load_ckpt(self.t2, T2_CKPT)
        if not unfreeze_t2:
            for p in self.t2.parameters():
                p.requires_grad = False
        self.unfreeze_t2 = unfreeze_t2

        self.native = build_task3_fused_model(input_channels_wave=1, input_channels_pattern=3, input_length=4800, dropout=0.5)
        _load_ckpt(self.native, T3N_CKPT)
        self.flow = build_task3_fused_model(input_channels_wave=1, input_channels_pattern=3, input_length=4800, dropout=0.5)
        _load_ckpt(self.flow, T3F_CKPT)

        # Preserve temporal sequence instead of GAP-only!
        # native/flow wave_block3 -> (B, 128, 600), pat_block2 -> (B, 64, 600)
        self.pool_n = AttentiveStatsPool(192, n_heads=4)
        self.pool_f = AttentiveStatsPool(192, n_heads=4)
        # Also keep raw pretrained scalar outputs!
        # Add lightweight UNet bottleneck temporal summary (128 ch -> 600)
        self.pool_u = nn.Sequential(
            nn.Conv1d(128, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        # Extra absolute-FHR context vector: [mu, log(sd), cov, zero_frac, q_shift, phase_placeholder]
        ctx_dim = 12
        self.tab_dim = tab_dim if use_tab else 0
        if self.tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(self.tab_dim),
                nn.Dropout(0.35),
                nn.Linear(self.tab_dim, 160),
                nn.SiLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(160, 80),
                nn.SiLU(inplace=True),
            )
            ctx_dim += 80

        # Also a clean direct skip from original official logits
        total_dim = 192 * 6 * 2 + 64 * 3 + 2 + ctx_dim
        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(dropout),
            nn.Linear(total_dim, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )
        # Learnable skip weight for original native/flow average logit
        self.skip_w = nn.Parameter(torch.tensor([0.6, 0.4, 0.0]))

    def _run_t2(self, x_t2: torch.Tensor):
        ctx = torch.enable_grad() if self.unfreeze_t2 else torch.no_grad()
        with ctx:
            z = x_t2
            skips = []
            for eb, pl in zip(self.t2.enc_blocks, self.t2.pools):
                z = eb(z)
                skips.append(z)
                z = pl(z)
            bn = self.t2.bottleneck(z)
            z = bn
            for up, adj, db, sk in zip(self.t2.up_samples, self.t2.dec_adjust, self.t2.dec_blocks, reversed(skips)):
                z = up(z)
                z = adj(z)
                if z.shape[-1] != sk.shape[-1]:
                    diff = sk.shape[-1] - z.shape[-1]
                    z = F.pad(z, (0, diff)) if diff > 0 else z[:, :, : sk.shape[-1]]
                z = db(torch.cat([z, sk], dim=1))
            probs = F.softmax(self.t2.out_conv(z), dim=1)
        return probs, bn

    def _run_branch(self, net, w_in: torch.Tensor, p_in: torch.Tensor):
        w = net.wave_block3(net.wave_block2(net.wave_block1(w_in)))
        p = net.pat_block2(net.pat_block1(p_in))
        # Official logit (pre-sigmoid)
        g = torch.cat([net.wave_gap(w), net.pat_gap(p)], dim=1).squeeze(-1)
        h = F.relu(net.classifier[0](g))
        h = net.classifier[2](h)  # dropout
        logit_orig = net.classifier[3](h).squeeze(-1)
        # Align w and p along time (600)
        if w.shape[-1] != p.shape[-1]:
            p = F.interpolate(p, size=w.shape[-1], mode="linear", align_corners=False)
        seq = torch.cat([w, p], dim=1)
        return seq, logit_orig

    def forward(self, filled: torch.Tensor, valid: torch.Tensor, zero: torch.Tensor,
                tab: torch.Tensor | None = None, seg_pre: torch.Tensor | None = None) -> torch.Tensor:
        # filled, valid, zero: (B, 4800)
        v = valid.float()
        x_t2 = ((filled - 110.0) / 50.0).clamp(-1.2, 2.0).unsqueeze(1)
        probs, bn = self._run_t2(x_t2)
        p_use = probs if (self.unfreeze_t2 or seg_pre is None) else seg_pre.float()

        mu = filled.mean(dim=1, keepdim=True)
        sd = filled.std(dim=1, unbiased=False, keepdim=True)
        w_in = ((filled - mu) / (sd + 1e-6)).unsqueeze(1)

        seq_n, ln = self._run_branch(self.native, w_in, p_use)
        seq_f, lf = self._run_branch(self.flow, w_in, p_use)

        fn = self.pool_n(seq_n)
        ff = self.pool_f(seq_f)
        hu = self.pool_u(bn)
        mid_u = hu.shape[-1] // 2
        fu = torch.cat([hu.mean(-1), hu.std(-1, unbiased=False), hu[:, :, mid_u:].mean(-1) - hu[:, :, :mid_u].mean(-1)], dim=1)

        # Global absolute context official CNN threw away!
        cov = v.mean(dim=1)
        zf = zero.float().mean(dim=1)
        mu_s = (mu.squeeze(1) - 140.0) / 15.0
        sd_s = torch.log1p(sd.squeeze(1)) - 2.0
        h0_mu = (filled[:, :2400].mean(1) - 140.0) / 15.0
        h1_mu = (filled[:, 2400:].mean(1) - 140.0) / 15.0
        h0_sd = torch.log1p(filled[:, :2400].std(1, unbiased=False)) - 2.0
        h1_sd = torch.log1p(filled[:, 2400:].std(1, unbiased=False)) - 2.0
        h0_cov = v[:, :2400].mean(1)
        h1_cov = v[:, 2400:].mean(1)
        d1_rms = torch.log1p((filled[:, 1:] - filled[:, :-1]).pow(2).mean(1).sqrt())
        d4_rms = torch.log1p((filled[:, 4:] - filled[:, :-4]).pow(2).mean(1).sqrt())
        ctx = torch.stack([mu_s, sd_s, cov, zf, h1_mu - h0_mu, h1_sd - h0_sd,
                           h0_sd, h1_sd, h1_cov - h0_cov, h0_mu, h1_mu, d1_rms - d4_rms], dim=1)
        parts = [fn, ff, fu, ln.unsqueeze(1), lf.unsqueeze(1), ctx]
        if self.tab_dim > 0 and tab is not None:
            parts.append(self.tab_net(tab))
        feat = torch.cat(parts, dim=1)
        res_logit = self.head(feat).squeeze(-1)
        return res_logit + self.skip_w[0] * ln + self.skip_w[1] * lf + self.skip_w[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=48)
    p.add_argument("--lr-head", type=float, default=8e-4)
    p.add_argument("--lr-back", type=float, default=1.5e-4)
    p.add_argument("--wd", type=float, default=2.5e-2)
    p.add_argument("--unfreeze-t2", action="store_true")
    p.add_argument("--use-tab", action="store_true")
    p.add_argument("--mixup", type=float, default=0.25)
    p.add_argument("--ls", type=float, default=0.03)
    p.add_argument("--rank-w", type=float, default=0.15)
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--teacher-logits", default="")
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=1.5)
    p.add_argument("--save-all-logits", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== Official-E2E-FT name={args.name} seed={args.seed} unfreeze_t2={args.unfreeze_t2} tab={args.use_tab} device={device} ===", flush=True)
    meta = load_meta()
    y, groups, align = meta["y"], meta["groups"], meta["alignment"]
    if args.fold >= 0:
        tr, ca = get_group_kfold(groups, 5, 77731)[args.fold]
        te = ca
    else:
        tr, ca, te = get_split(groups)

    t0 = time.time()
    waves = np.asarray(np.load(WAVES_PATH, mmap_mode="r"))
    filled, valid, zero = prefill_waves(waves)
    print(f"Prefilled {len(y)} waves in {time.time()-t0:.1f}s", flush=True)

    tab_arr = None
    tab_dim = 0
    if args.use_tab:
        clin = np.load(CLINICAL_PATH)["X"].astype(np.float32)
        z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
        m339 = meta["x339"]
        X_raw = np.nan_to_num(np.hstack([clin, z213, m339]))
        med = np.median(X_raw[tr], axis=0)
        iqr = np.maximum(np.percentile(X_raw[tr], 75, axis=0) - np.percentile(X_raw[tr], 25, axis=0), 1e-3)
        tab_arr = np.clip((X_raw - med) / iqr, -8.0, 8.0).astype(np.float32)
        tab_dim = tab_arr.shape[1]

    teacher_logit = None
    if args.teacher_logits:
        td = np.load(args.teacher_logits)
        t_map = dict(zip(td["groups"].tolist(), td["logits"].tolist()))
        teacher_logit = np.array([t_map[int(g)] for g in groups], dtype=np.float32)
        print(f"Loaded teacher KD: alpha={args.kd_alpha} T={args.kd_temp}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = DualOfficialEndToEnd(unfreeze_t2=args.unfreeze_t2, use_tab=args.use_tab, tab_dim=tab_dim).to(device)
    ema = copy.deepcopy(model).eval()

    # Differential LR
    back_params, head_params = [], []
    for nm, pr in model.named_parameters():
        if not pr.requires_grad:
            continue
        if nm.startswith(("native.", "flow.", "t2.")):
            back_params.append(pr)
        else:
            head_params.append(pr)
    opt = torch.optim.AdamW(
        [{"params": back_params, "lr": args.lr_back}, {"params": head_params, "lr": args.lr_head}],
        weight_decay=args.wd,
    )
    steps_per_ep = math.ceil(len(tr) / args.bs)
    total_steps = steps_per_ep * args.epochs
    warmup = int(0.08 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(warmup, 1) if s < warmup else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def aug_raw(fb, vb, zb):
        B, T = fb.shape
        shifts = torch.randint(-120, 121, (B,), device=device)
        idx = (torch.arange(T, device=device).unsqueeze(0) + shifts.unsqueeze(1)).clamp(0, T - 1)
        fb = torch.gather(fb, 1, idx)
        vb = torch.gather(vb, 1, idx)
        zb = torch.gather(zb, 1, idx)
        mu_r = fb.mean(1, keepdim=True)
        sc = 1.0 + (torch.rand(B, 1, device=device) * 2 - 1) * 0.05
        off = (torch.rand(B, 1, device=device) * 2 - 1) * 2.5
        fb = (fb - mu_r) * sc + mu_r + off + torch.randn_like(fb) * 0.30
        return fb.clamp(50.0, 210.0), vb, zb

    @torch.inference_mode()
    def predict(net, idxs):
        net.eval()
        out = []
        for s in range(0, len(idxs), 64):
            bi = idxs[s : s + 64]
            fb = torch.from_numpy(filled[bi]).float().to(device)
            vb = torch.from_numpy(valid[bi]).to(device)
            zb = torch.from_numpy(zero[bi]).to(device)
            tb = torch.from_numpy(tab_arr[bi]).to(device) if tab_arr is not None else None
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out.append(net(fb, vb, zb, tb).float().cpu().numpy())
        return np.concatenate(out)

    rng = np.random.default_rng(args.seed)
    best_auc, best_ep, best_ca, best_state, stale = -1.0, 0, None, None, 0
    t_s = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        if not args.unfreeze_t2:
            model.t2.eval()
        perm = rng.permutation(tr)
        lsum = 0.0
        for s in range(0, len(perm), args.bs):
            bi = perm[s : s + args.bs]
            if len(bi) < 4:
                continue
            fb = torch.from_numpy(filled[bi]).float().to(device)
            vb = torch.from_numpy(valid[bi]).to(device)
            zb = torch.from_numpy(zero[bi]).to(device)
            fb, vb, zb = aug_raw(fb, vb, zb)
            tb = torch.from_numpy(tab_arr[bi]).to(device) if tab_arr is not None else None
            if tb is not None:
                tb = tb + torch.randn_like(tb) * 0.05
            yb = torch.from_numpy(y[bi]).float().to(device)
            yb_s = yb * (1.0 - args.ls) + 0.5 * args.ls
            t_soft = torch.sigmoid(torch.from_numpy(teacher_logit[bi]).to(device) / args.kd_temp) if teacher_logit is not None else None

            if args.mixup > 0 and rng.random() < 0.4:
                lam = float(rng.beta(args.mixup, args.mixup))
                mp = torch.randperm(fb.size(0), device=device)
                fb = lam * fb + (1 - lam) * fb[mp]
                if tb is not None:
                    tb = lam * tb + (1 - lam) * tb[mp]
                yb_s = lam * yb_s + (1 - lam) * yb_s[mp]
                if t_soft is not None:
                    t_soft = lam * t_soft + (1 - lam) * t_soft[mp]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(fb, vb, zb, tb)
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
                    pe.mul_(0.99).add_(pm, alpha=0.01)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

        ca_r = predict(model, ca)
        ca_e = predict(ema, ca)
        ar, ae = roc_auc_score(y[ca], ca_r), roc_auc_score(y[ca], ca_e)
        use_e = (ae >= ar) and (ep >= 3)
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
            print(f"  ep {ep:2d}/{args.epochs} [{time.time()-t_s:5.1f}s] loss={lsum/steps_per_ep:.4f} raw={ar:.5f} ema={ae:.5f} "
                  f"E={roc_auc_score(y[ca][em], cp[em]):.4f} L={roc_auc_score(y[ca][lm], cp[lm]):.4f}{tag}", flush=True)
        if stale >= 6 and ep >= 10:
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
