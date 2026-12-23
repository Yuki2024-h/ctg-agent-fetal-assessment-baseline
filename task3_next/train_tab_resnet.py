"""Fast GPU Residual Tabular Neural Net (RealMLP / ResNet-Tabular) on 1,850 zero-leakage features!

Features:
- 100% zero Task3-official weights (pure FHR + Task2-seg clinical V1+V2+213+339 features!)
- RankGauss (QuantileTransformer) fitted strictly on tr!
- Feature dropout + Mixup + Label smoothing + Smooth Pairwise Rank Loss + EMA + Multi-seed bagging!
- Optional leak-free KD from teacher_oof_pure30.npz!
- Supports BOTH single-window 20-min (phase-aware & phase-split!) AND paired 30-min!
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from common import CLINICAL_PATH, TRAIN_NPZ, eval_report, find_best_threshold, get_split, load_meta
from train_dl import OUT_DIR, pairwise_auc_loss
from train_gbdt_v2 import V2_PATH


class TabResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabResNet(nn.Module):
    def __init__(self, in_dim: int, dim: int = 256, n_blocks: int = 2, dropout: float = 0.38):
        super().__init__()
        self.in_drop = nn.Dropout(0.25)
        self.stem = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim))
        self.blocks = nn.Sequential(*[TabResBlock(dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(inplace=True), nn.Dropout(0.3), nn.Linear(dim, 1))
        # Direct linear skip (great for well-behaved RankGauss biomedical features!)
        self.lin_skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xd = self.in_drop(x)
        h = self.blocks(self.stem(xd))
        return self.head(h).squeeze(-1) + 0.5 * self.lin_skip(xd).squeeze(-1)


def train_seed(Xtr, ytr, Xca, yca, Xte, t_soft_tr=None, kd_alpha=0.0, kd_temp=1.5,
               seed=42, epochs=28, bs=128, lr=8e-4, wd=6e-2, mixup=0.4, ls=0.04, rank_w=0.15, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    Xtr_t = torch.from_numpy(Xtr).to(dev)
    ytr_t = torch.from_numpy(ytr).float().to(dev)
    Xca_t = torch.from_numpy(Xca).to(dev)
    Xte_t = torch.from_numpy(Xte).to(dev)
    ts_t = torch.from_numpy(t_soft_tr).float().to(dev) if t_soft_tr is not None else None

    model = TabResNet(Xtr.shape[1], dim=256, n_blocks=2, dropout=0.40).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = math.ceil(len(Xtr) / bs)
    tot = steps * epochs
    warm = int(0.1 * tot)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(tot - warm, 1)))
    )
    best_auc, best_ca, best_te = -1.0, None, None
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr))).to(dev)
        for s in range(0, len(perm), bs):
            bi = perm[s:s+bs]
            if len(bi) < 8:
                continue
            xb = Xtr_t[bi] + torch.randn_like(Xtr_t[bi]) * 0.08
            yb = ytr_t[bi] * (1 - ls) + 0.5 * ls
            tb = ts_t[bi] if ts_t is not None else None
            if mixup > 0 and rng.random() < 0.55:
                lam = float(rng.beta(mixup, mixup))
                mp = torch.randperm(len(bi), device=dev)
                xb = lam * xb + (1 - lam) * xb[mp]
                yb = lam * yb + (1 - lam) * yb[mp]
                if tb is not None:
                    tb = lam * tb + (1 - lam) * tb[mp]
            opt.zero_grad(set_to_none=True)
            z = model(xb)
            loss = F.binary_cross_entropy_with_logits(z, yb)
            if rank_w > 0:
                loss = loss + rank_w * pairwise_auc_loss(z, (yb > 0.5).float())
            if tb is not None and kd_alpha > 0:
                loss = (1 - kd_alpha) * loss + kd_alpha * F.binary_cross_entropy_with_logits(z / kd_temp, tb) * (kd_temp ** 2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(pm, alpha=0.015)
        with torch.no_grad():
            ema.eval()
            model.eval()
            pc_e = ema(Xca_t).cpu().numpy()
            pc_r = model(Xca_t).cpu().numpy()
            ae, ar = roc_auc_score(yca, pc_e), roc_auc_score(yca, pc_r)
            use_e = ae >= ar
            cur = ae if use_e else ar
            if cur > best_auc:
                best_auc = cur
                best_ca = pc_e if use_e else pc_r
                best_te = (ema if use_e else model)(Xte_t).cpu().numpy()
    return best_ca, best_te


def main():
    t0 = time.time()
    meta = load_meta()
    y, g, a = meta["y"], meta["groups"], meta["alignment"]
    tr, ca, te = get_split(g)

    c1 = np.load(CLINICAL_PATH)["X"].astype(np.float32)
    c2 = np.load(V2_PATH)["X"].astype(np.float32)
    z213 = np.load(TRAIN_NPZ)["X"].astype(np.float32)
    X_pure = np.nan_to_num(np.hstack([c1, c2, z213, meta["x339"]]).astype(np.float32))
    # Remove near-constant columns on tr
    keep = X_pure[tr].std(0) > 1e-6
    X_pure = X_pure[:, keep]

    td = np.load(OUT_DIR / "teacher_oof_pure30.npz")
    t_map = dict(zip(td["groups"].tolist(), td["logits"].tolist()))
    t_logit = np.array([t_map[int(gg)] for gg in g], dtype=np.float32)
    t_soft_tr = expit(t_logit[tr] / 1.5).astype(np.float32)

    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42, subsample=12000)
    Xq_tr = np.clip(qt.fit_transform(X_pure[tr]).astype(np.float32), -5, 5)
    Xq_ca = np.clip(qt.transform(X_pure[ca]).astype(np.float32), -5, 5)
    Xq_te = np.clip(qt.transform(X_pure[te]).astype(np.float32), -5, 5)
    # Add phase column
    Xp_tr = np.hstack([Xq_tr, a[tr, None]])
    Xp_ca = np.hstack([Xq_ca, a[ca, None]])
    Xp_te = np.hstack([Xq_te, a[te, None]])

    print(f"Prepared RankGauss pure features {Xp_tr.shape} in {time.time()-t0:.1f}s", flush=True)

    # 1. Single-window NO-KD (5 seeds)
    cs, ts = [], []
    for sd in (42, 137, 2026, 777, 999):
        c_, t_ = train_seed(Xp_tr, y[tr], Xp_ca, y[ca], Xp_te, seed=sd, epochs=26, kd_alpha=0.0)
        cs.append(c_); ts.append(t_)
    ca_nkd, te_nkd = np.mean(cs, 0), np.mean(ts, 0)
    eval_report(y[ca], expit(ca_nkd), a[ca], "tabres_s20_nokd CAL")
    eval_report(y[te], expit(te_nkd), a[te], "tabres_s20_nokd TE")

    # 2. Single-window WITH pure 30m OOF Teacher KD (5 seeds!)
    cs, ts = [], []
    for sd in (42, 137, 2026, 777, 999):
        c_, t_ = train_seed(Xp_tr, y[tr], Xp_ca, y[ca], Xp_te, t_soft_tr=t_soft_tr, kd_alpha=0.40, kd_temp=1.5, seed=sd + 10, epochs=28)
        cs.append(c_); ts.append(t_)
    ca_kd, te_kd = np.mean(cs, 0), np.mean(ts, 0)
    eval_report(y[ca], expit(ca_kd), a[ca], "tabres_s20_KD CAL")
    eval_report(y[te], expit(te_kd), a[te], "tabres_s20_KD TE")

    # 3. Single-window PHASE-SPLIT WITH KD (3 seeds each!)
    ca_ps, te_ps = np.zeros(len(ca)), np.zeros(len(te))
    for pv, nm in ((-1.0, "E"), (1.0, "L")):
        mtr, mc, mt = a[tr] == pv, a[ca] == pv, a[te] == pv
        cs, ts = [], []
        for sd in (42, 137, 2026):
            c_, t_ = train_seed(Xq_tr[mtr], y[tr[mtr]], Xq_ca[mc], y[ca[mc]], Xq_te[mt],
                                t_soft_tr=t_soft_tr[mtr], kd_alpha=0.45 if pv < 0 else 0.30, kd_temp=1.5, seed=sd, epochs=28)
            cs.append(c_); ts.append(t_)
        ca_ps[mc], te_ps[mt] = np.mean(cs, 0), np.mean(ts, 0)
    eval_report(y[ca], expit(ca_ps), a[ca], "tabres_s20_phKD CAL")
    eval_report(y[te], expit(te_ps), a[te], "tabres_s20_phKD TE")

    # 4. Pair-30m pure TabResNet (5 seeds!)
    p_ord = np.lexsort((a, g))
    gp = g[p_ord].reshape(-1, 2)[:, 0]
    yp = y[p_ord].reshape(-1, 2)[:, 0]
    tr_g, ca_g, te_g = set(g[tr].tolist()), set(g[ca].tolist()), set(g[te].tolist())
    ptr = np.flatnonzero([x in tr_g for x in gp])
    pca = np.flatnonzero([x in ca_g for x in gp])
    pte = np.flatnonzero([x in te_g for x in gp])
    Xp30 = X_pure[p_ord].reshape(-1, 2, X_pure.shape[1])
    Xp30 = np.hstack([Xp30[:, 0], Xp30[:, 1]])
    qtp = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42, subsample=9000)
    P_tr = np.clip(qtp.fit_transform(Xp30[ptr]).astype(np.float32), -5, 5)
    P_ca = np.clip(qtp.transform(Xp30[pca]).astype(np.float32), -5, 5)
    P_te = np.clip(qtp.transform(Xp30[pte]).astype(np.float32), -5, 5)
    cs, ts = [], []
    for sd in (42, 137, 2026, 777, 999):
        c_, t_ = train_seed(P_tr, yp[ptr], P_ca, yp[pca], P_te, seed=sd, epochs=26, bs=128, wd=8e-2, mixup=0.45)
        cs.append(c_); ts.append(t_)
    pc30, pt30 = np.mean(cs, 0), np.mean(ts, 0)
    eval_report(yp[pca], expit(pc30), np.ones(len(pca)), "tabres_p30 CAL")
    eval_report(yp[pte], expit(pt30), np.ones(len(pte)), "tabres_p30 TE")

    np.savez(
        OUT_DIR / "tab_resnet_pure.npz",
        cal_idx=ca, test_idx=te,
        nokd_cal=ca_nkd, nokd_te=te_nkd,
        kd_cal=ca_kd, kd_te=te_kd,
        phkd_cal=ca_ps, phkd_te=te_ps,
        pair_cal_idx=pca, pair_te_idx=pte,
        p30_cal=pc30, p30_te=pt30,
    )
    print(f"ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
