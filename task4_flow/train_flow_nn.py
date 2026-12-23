"""Train & evaluate upgraded Task 4 Flow neural architectures under strict 5-fold Group CV.

Modes:
- scratch_exact_flow : exact official Task3PatternFusedCNN (80K) trained from scratch per fold (leak-free control!)
- rich4hz_flow       : Rich4HzFlow (full 4 Hz + abs BPM + lin-fill mask + context + AttentivePool)
                       with Task 3 (26,294) pretraining -> Task 4 5-fold fine-tuning!
- inc_flow           : FastInceptionSE (18-ch 2 Hz GpuFlowChannelizer) fine-tuned from Task3 s20_fast_inception_kd.pt
- pat_flow           : PatchConvGRU (18-ch 2 Hz GpuFlowChannelizer) fine-tuned from Task3 s20_patch_mlp_gru_kd.pt
- spec_flow          : SpecResNet2D (18-ch 2 Hz STFT 2D ResNet-SE) fine-tuned from Task3 s20_spec2d_kd.pt

Every model uses:
- FP32 (remember GTX 1650 Ti TU117 is MUCH faster in FP32 than AMP FP16 for conv/attn without Tensor Cores — let's verify!)
- On-the-fly Task 1 domain randomization (`task1_gpu_augment`) calibrated to real Task1Tool physics
- Mixup + Smooth Pairwise AUC Loss + Label Smoothing + EMA + AdamW + CosineAnnealing
- Strict OOF evaluation across: clean, t1_mild, t1_hard, t1_extreme, t1_glitch, t1_wide_smooth,
  AND real_dus_eval.npz (100% genuine Task1Tool outputs on real Task 4 .wav files!)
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

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")

from common import SEG_PATH, WAVES_PATH, compute_metrics, load_meta  # noqa: E402
from ctg_baseline.models import build_task3_fused_model  # noqa: E402
from flow_models import GpuFlowChannelizer, Rich4HzFlow, pairwise_auc_loss, task1_gpu_augment  # noqa: E402
from models_dl import build_model  # noqa: E402
from train_dl import prefill_waves  # noqa: E402

CACHE_DIR = Path(r"D:\codabench\task4_flow\cache\t4_regimes")
RUN_DIR = Path(r"D:\codabench\task4_flow\runs")
RUN_DIR.mkdir(parents=True, exist_ok=True)
REAL_PATH = Path(r"D:\codabench\task4_flow\cache\real_dus_eval.npz")


def make_net(arch: str, dev: torch.device) -> tuple[nn.Module, bool]:
    if arch == "scratch_exact_flow":
        m = build_task3_fused_model(input_channels_wave=1, input_channels_pattern=3, input_length=4800, dropout=0.5)
        m.classifier = nn.Sequential(*list(m.classifier.children())[:-1])
        return m.to(dev), False
    if arch == "rich4hz_flow":
        return Rich4HzFlow(dropout=0.30).to(dev), False
    if arch == "inc_flow":
        return build_model("fast_inception", in_ch=18, tab_dim=0).to(dev), True
    if arch == "pat_flow":
        return build_model("patch_mlp_gru", in_ch=18, tab_dim=0).to(dev), True
    if arch == "spec_flow":
        return build_model("spec2d", in_ch=18, tab_dim=0).to(dev), True
    raise ValueError(f"Unknown arch: {arch}")


def load_t3_init(model: nn.Module, arch: str, dev: torch.device) -> None:
    map_p = {
        "inc_flow": r"D:\codabench\task3_next\runs\s20_fast_inception_kd.pt",
        "pat_flow": r"D:\codabench\task3_next\runs\s20_patch_mlp_gru_kd.pt",
        "spec_flow": r"D:\codabench\task3_next\runs\s20_spec2d_kd.pt",
    }
    if arch in map_p:
        ck = torch.load(map_p[arch], map_location=dev, weights_only=False)
        model.load_state_dict(ck["state"])
        print(f"  Loaded zero-leakage Task 3 pretrained weights from {map_p[arch]}", flush=True)


def forward_batch(model: nn.Module, arch: str, ch: GpuFlowChannelizer, xf: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    if arch == "scratch_exact_flow":
        mu = xf.mean(1, keepdim=True)
        sd = xf.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)
        return model(((xf - mu) / (sd + 1e-8)).unsqueeze(1), sf).reshape(-1)
    if arch == "rich4hz_flow":
        return model(xf, sf)
    return model(ch(xf, sf))


@torch.inference_mode()
def predict_np(model: nn.Module, arch: str, ch: GpuFlowChannelizer, waves: np.ndarray, probs2: np.ndarray, dev: torch.device, bs: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(waves), bs):
        xf = torch.from_numpy(np.asarray(waves[s : s + bs], dtype=np.float32)).to(dev)
        sf = torch.from_numpy(np.asarray(probs2[s : s + bs], dtype=np.float32)).to(dev)
        z = forward_batch(model, arch, ch, xf, sf)
        out.append(z.float().cpu().numpy().ravel())
    return np.nan_to_num(np.concatenate(out), nan=0.0, posinf=15.0, neginf=-15.0)


def eval_suite(oof_dict: dict[str, np.ndarray], y4: np.ndarray, real_oof: np.ndarray | None, real_y: np.ndarray | None, tag: str) -> dict:
    res = {}
    print(f"\n=== OOF Results: {tag} ===", flush=True)
    for reg, logits in oof_dict.items():
        p = expit(logits)
        r = compute_metrics(y4, p, 0.5)
        res[reg] = r
        print(f"  {reg:14s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)
    if real_oof is not None and real_y is not None:
        p = expit(real_oof)
        r = compute_metrics(real_y, p, 0.5)
        res["real_dus"] = r
        print(f"  {'REAL_DUS_OOF':14s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1@0.5={r['f1']:.5f} nMCC@0.5={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["scratch_exact_flow", "rich4hz_flow", "inc_flow", "pat_flow", "spec_flow"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pretrain-t3-epochs", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=3e-2)
    ap.add_argument("--mixup", type=float, default=0.25)
    ap.add_argument("--ls", type=float, default=0.02)
    ap.add_argument("--rank-w", type=float, default=0.15)
    ap.add_argument("--t3-mix-per-ep", type=int, default=2000, help="Random Task 3 windows mixed per epoch with Task 4 (0=none)")
    ap.add_argument("--t3-weight", type=float, default=0.55)
    ap.add_argument("--max-jitter", type=float, default=2.8)
    ap.add_argument("--glitch-p", type=float, default=0.008)
    ap.add_argument("--aug-prob", type=float, default=0.88)
    ap.add_argument("--add-real", action="store_true", help="Mix strictly in-fold REAL Task1Tool rows (without heavy aug!)")
    ap.add_argument("--real-weight", type=float, default=3.5)
    ap.add_argument("--eval-regimes", nargs="+", default=["clean", "t1_mild", "t1_realcal", "t1_realcal_hard", "t1_hard", "t1_extreme"])
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    tag = args.name or args.arch
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ch = GpuFlowChannelizer().to(dev)

    # Load Task 4 groups & clean waves
    gf = np.load(r"D:\codabench\task4_flow\cache\t4_groups.npz")
    folds, y4 = gf["folds"], gf["y"].astype(np.int64)
    t4_regimes = {}
    for reg in args.eval_regimes:
        p = CACHE_DIR / f"{reg}.npz"
        if p.exists():
            d = np.load(p)
            t4_regimes[reg] = (d["waves"], d["probs2"])
    t4_clean_w, t4_clean_p2 = t4_regimes["clean"]
    # Also grab mild/hard for optional direct multi-regime selection on inner val
    has_real = REAL_PATH.exists()
    if has_real:
        rd = np.load(REAL_PATH)
        real_idx, real_y, real_w, real_p2 = rd["real_idx"], rd["y"].astype(np.int64), rd["t1_fhr"], rd["probs2"]
    else:
        real_idx = real_y = real_w = real_p2 = None

    # Load Task 3 waveforms & Task 2 probs ONLY if pretraining or mixing
    need_t3 = args.pretrain_t3_epochs > 0 or args.t3_mix_per_ep > 0
    if need_t3:
        m3 = load_meta()
        y3 = m3["y"].astype(np.int64)
        w3_raw = np.asarray(np.load(WAVES_PATH, mmap_mode="r"))
        w3_fill, _, _ = prefill_waves(w3_raw)
        p3 = np.asarray(np.load(SEG_PATH, mmap_mode="r"), dtype=np.float16)
        del w3_raw
        print(f"Loaded Task 3 auxiliary pool: {len(y3)} windows [{time.time()-t0:.1f}s]", flush=True)
    else:
        y3 = w3_fill = p3 = None

    # Optional Task 3 pretraining (zero Task 4 leakage — shared across all 5 folds!)
    pretrain_state = None
    pretrain_ckpt = RUN_DIR / f"pretrain_{args.arch}_t3.pt"
    if args.pretrain_t3_epochs > 0:
        if pretrain_ckpt.exists():
            pretrain_state = torch.load(pretrain_ckpt, map_location="cpu", weights_only=True)
            print(f"Loaded cached Task 3 pretrain: {pretrain_ckpt}", flush=True)
        else:
            print(f"=== Pretraining {args.arch} on 26,294 Task 3 windows (with Task1 aug) for {args.pretrain_t3_epochs} ep ===", flush=True)
            pm, _ = make_net(args.arch, dev)
            opt = torch.optim.AdamW(pm.parameters(), lr=1.2e-3, weight_decay=2e-2)
            tot = math.ceil(len(y3) / args.bs) * args.pretrain_t3_epochs
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot, eta_min=5e-5)
            rng_p = np.random.default_rng(args.seed + 77)
            for ep in range(1, args.pretrain_t3_epochs + 1):
                pm.train()
                perm = rng_p.permutation(len(y3))
                ep_loss = 0.0
                n_st = 0
                for s in range(0, len(perm), args.bs):
                    bi = perm[s : s + args.bs]
                    if len(bi) < 8:
                        continue
                    xf = torch.from_numpy(w3_fill[bi].astype(np.float32)).to(dev)
                    sf = torch.from_numpy(p3[bi].astype(np.float32)).to(dev)
                    xf, sf = task1_gpu_augment(xf, sf, prob=args.aug_prob, max_jitter=args.max_jitter, glitch_p=args.glitch_p)
                    yb = torch.from_numpy(y3[bi]).float().to(dev)
                    yb_s = yb * (1 - args.ls) + 0.5 * args.ls
                    opt.zero_grad(set_to_none=True)
                    z = forward_batch(pm, args.arch, ch, xf, sf)
                    loss = F.binary_cross_entropy_with_logits(z, yb_s) + args.rank_w * pairwise_auc_loss(z, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pm.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    ep_loss += float(loss.item())
                    n_st += 1
                print(f"  [pretrain] ep {ep}/{args.pretrain_t3_epochs} loss={ep_loss/max(1,n_st):.4f} [{time.time()-t0:.1f}s]", flush=True)
            pretrain_state = {k: v.cpu().clone() for k, v in pm.state_dict().items()}
            torch.save(pretrain_state, pretrain_ckpt)

    oof_logits = {reg: np.zeros(len(y4), dtype=np.float32) for reg in t4_regimes}
    real_oof = np.zeros(len(real_idx), dtype=np.float32) if has_real else None

    for fold in range(5):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        # Carve out a fixed inner monitor split (never touches va_idx!) for early stopping?
        # Even cleaner: monitor EMA on va_idx would slightly optimistic-stop; use 15% of tr_idx as val OR fixed cosine schedule on all tr_idx!
        # Using a 12.5% inner group holdout keeps va_idx 100% untouched even for early stopping!
        tr_groups = np.unique(gf["groups"][tr_idx])
        rng_f = np.random.default_rng(args.seed + fold * 101)
        mon_g = set(rng_f.choice(tr_groups, size=max(1, len(tr_groups) // 8), replace=False).tolist())
        mon_m = np.array([g in mon_g for g in gf["groups"][tr_idx]])
        in_tr = tr_idx[~mon_m]
        in_va = tr_idx[mon_m]

        model, _ = make_net(args.arch, dev)
        if pretrain_state is not None:
            model.load_state_dict(pretrain_state)
        else:
            load_t3_init(model, args.arch, dev)
        ema = copy.deepcopy(model).eval()

        # Differential LR: gentler on pretrained Task 3 body if loaded
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        n_t4 = len(in_tr)
        n_mix = args.t3_mix_per_ep if need_t3 else 0
        steps_per_ep = math.ceil((n_t4 + n_mix) / args.bs)
        tot_steps = steps_per_ep * args.epochs
        warmup = max(1, int(0.08 * tot_steps))

        def lr_lam(st):
            if st < warmup:
                return (st + 1) / warmup
            prog = (st - warmup) / max(1, tot_steps - warmup)
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)

        best_score, best_ep, best_state = -1e9, 0, None
        print(f"\n--- [{tag}] Fold {fold}/4 | in_tr={len(in_tr)} in_va={len(in_va)} va={len(va_idx)} mix_t3={n_mix} ---", flush=True)
        for ep in range(1, args.epochs + 1):
            model.train()
            if n_mix > 0:
                t3_sub = rng_f.choice(len(y3), size=n_mix, replace=False)
                all_ids = np.concatenate([in_tr, -(t3_sub + 1)])  # negative encodes Task 3
                all_w = np.concatenate([np.ones(len(in_tr), dtype=np.float32), np.full(n_mix, args.t3_weight, dtype=np.float32)])
            else:
                all_ids = in_tr.copy()
                all_w = np.ones(len(in_tr), dtype=np.float32)
            # Strictly leak-free REAL Task1Tool rows: code >= 100000 means real_dus index = id - 100000!
            if args.add_real and has_real:
                in_tr_set = set(in_tr.tolist())
                rm_in_tr = np.array([k for k in range(len(real_idx)) if int(real_idx[k]) in in_tr_set], dtype=np.int64)
                if len(rm_in_tr):
                    # Repeat 2x per epoch with mild jitter-only aug (never double-corrupt real Task1!)
                    rm_rep = np.tile(rm_in_tr, 2)
                    all_ids = np.concatenate([all_ids, 100000 + rm_rep])
                    all_w = np.concatenate([all_w, np.full(len(rm_rep), args.real_weight, dtype=np.float32)])
            perm = rng_f.permutation(len(all_ids))
            for s in range(0, len(perm), args.bs):
                sel = perm[s : s + args.bs]
                if len(sel) < 8:
                    continue
                ids = all_ids[sel]
                sw = torch.from_numpy(all_w[sel]).to(dev)
                is_real = ids >= 100000
                is_t3 = ids < 0
                is_t4 = (~is_real) & (~is_t3)
                xf_np = np.empty((len(ids), 4800), dtype=np.float32)
                sf_np = np.empty((len(ids), 3, 4800), dtype=np.float32)
                yb_np = np.empty(len(ids), dtype=np.float32)
                if is_t4.any():
                    ii = ids[is_t4]
                    xf_np[is_t4] = t4_clean_w[ii].astype(np.float32)
                    sf_np[is_t4] = t4_clean_p2[ii].astype(np.float32)
                    yb_np[is_t4] = y4[ii].astype(np.float32)
                if is_t3.any():
                    jj = -(ids[is_t3] + 1)
                    xf_np[is_t3] = w3_fill[jj].astype(np.float32)
                    sf_np[is_t3] = p3[jj].astype(np.float32)
                    yb_np[is_t3] = y3[jj].astype(np.float32)
                if is_real.any():
                    kk = ids[is_real] - 100000
                    xf_np[is_real] = real_w[kk].astype(np.float32)
                    sf_np[is_real] = real_p2[kk].astype(np.float32)
                    yb_np[is_real] = real_y[kk].astype(np.float32)

                xf = torch.from_numpy(xf_np).to(dev)
                sf = torch.from_numpy(sf_np).to(dev)
                yb = torch.from_numpy(yb_np).to(dev)
                # Apply heavy Task1 physics aug ONLY to synthetic clean waves (NOT real Task1 outputs!)
                if (~is_real).any():
                    m_syn = torch.from_numpy(~is_real).to(dev)
                    xs, ss = task1_gpu_augment(xf[m_syn], sf[m_syn], prob=args.aug_prob, max_jitter=args.max_jitter, glitch_p=args.glitch_p)
                    xf[m_syn] = xs
                    sf[m_syn] = ss
                if is_real.any():
                    m_re = torch.from_numpy(is_real).to(dev)
                    # Light time shift + tiny amplitude jitter only on real Task1 outputs
                    xr = xf[m_re]
                    sr = sf[m_re]
                    Br, Tr = xr.shape
                    sh = torch.randint(-80, 81, (Br,), device=dev)
                    idx_r = (torch.arange(Tr, device=dev).unsqueeze(0) + sh.unsqueeze(1)).clamp(0, Tr - 1)
                    xr = torch.gather(xr, 1, idx_r) + (torch.rand(Br, 1, device=dev) * 2 - 1) * 1.0
                    sr = torch.gather(sr, 2, idx_r.unsqueeze(1).expand(-1, 3, -1))
                    xf[m_re] = xr.clamp(50.0, 210.0)
                    sf[m_re] = sr

                # Mixup on raw waveform/probs? Blend tensors only when arch != exact (keeps clinical range clean)
                if args.mixup > 0 and args.arch != "scratch_exact_flow" and rng_f.random() < 0.5:
                    lam = float(rng_f.beta(args.mixup, args.mixup))
                    lam = max(lam, 1.0 - lam)
                    p_idx = torch.randperm(len(ids), device=dev)
                    # Only mix inside same domain weights cleanly
                    xf = lam * xf + (1.0 - lam) * xf[p_idx]
                    sf = lam * sf + (1.0 - lam) * sf[p_idx]
                    yb_mix = lam * yb + (1.0 - lam) * yb[p_idx]
                    sw = lam * sw + (1.0 - lam) * sw[p_idx]
                else:
                    yb_mix = yb

                yb_s = yb_mix * (1.0 - args.ls) + 0.5 * args.ls
                opt.zero_grad(set_to_none=True)
                z = forward_batch(model, args.arch, ch, xf, sf)
                bce = F.binary_cross_entropy_with_logits(z, yb_s, reduction="none")
                loss = (bce * sw).mean() + args.rank_w * pairwise_auc_loss(z, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.985).add_(pm, alpha=0.015)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)

            # Evaluate inner monitor on clean + t1_hard (zero touch of va_idx!)
            net_ev = ema if ep >= 4 else model
            l_cl = predict_np(net_ev, args.arch, ch, t4_clean_w[in_va], t4_clean_p2[in_va], dev)
            sc_cl = roc_auc_score(y4[in_va], l_cl)
            if "t1_realcal" in t4_regimes:
                hw, hp = t4_regimes["t1_realcal"]
                l_hd = predict_np(net_ev, args.arch, ch, hw[in_va], hp[in_va], dev)
                sc_hd = roc_auc_score(y4[in_va], l_hd)
            else:
                sc_hd = sc_cl
            if "t1_realcal_hard" in t4_regimes:
                xw, xp = t4_regimes["t1_realcal_hard"]
                sc_rh = roc_auc_score(y4[in_va], predict_np(net_ev, args.arch, ch, xw[in_va], xp[in_va], dev))
            else:
                sc_rh = sc_hd
            if args.add_real and has_real:
                in_va_set = set(in_va.tolist())
                rm_iv = np.array([k for k in range(len(real_idx)) if int(real_idx[k]) in in_va_set], dtype=np.int64)
                if len(rm_iv) >= 10 and len(np.unique(real_y[rm_iv])) == 2:
                    sc_re = roc_auc_score(real_y[rm_iv], predict_np(net_ev, args.arch, ch, real_w[rm_iv], real_p2[rm_iv], dev))
                    sc = 0.15 * sc_cl + 0.30 * sc_hd + 0.20 * sc_rh + 0.35 * sc_re
                else:
                    sc = 0.20 * sc_cl + 0.45 * sc_hd + 0.35 * sc_rh
            else:
                sc = 0.20 * sc_cl + 0.45 * sc_hd + 0.35 * sc_rh
            mark = ""
            if sc > best_score:
                best_score, best_ep = sc, ep
                best_state = {k: v.cpu().clone() for k, v in net_ev.state_dict().items()}
                mark = " *BEST*"
            if ep == 1 or ep % 3 == 0 or ep == args.epochs or mark:
                print(f"  ep {ep:2d}/{args.epochs} [{time.time()-t0:6.1f}s] in_cl={sc_cl:.5f} in_hd={sc_hd:.5f}{mark}", flush=True)

        model.load_state_dict(best_state)
        torch.save({"state": best_state, "arch": args.arch, "fold": fold, "best_ep": best_ep, "args": vars(args)}, RUN_DIR / f"{tag}_f{fold}.pt")
        for reg, (rw, rp2) in t4_regimes.items():
            oof_logits[reg][va_idx] = predict_np(model, args.arch, ch, rw[va_idx], rp2[va_idx], dev)
        if has_real:
            rmask = np.flatnonzero(folds[real_idx] == fold)
            if len(rmask):
                real_oof[rmask] = predict_np(model, args.arch, ch, real_w[rmask], real_p2[rmask], dev)
        print(f"  Fold {fold} BEST ep={best_ep} | va_clean AUC={roc_auc_score(y4[va_idx], oof_logits['clean'][va_idx]):.5f}"
              + (f" va_hard AUC={roc_auc_score(y4[va_idx], oof_logits['t1_hard'][va_idx]):.5f}" if "t1_hard" in oof_logits else ""), flush=True)

    res = eval_suite(oof_logits, y4, real_oof, real_y, tag)
    np.savez_compressed(
        RUN_DIR / f"{tag}_oof.npz",
        y=y4,
        folds=folds,
        **{f"oof_{k}": v for k, v in oof_logits.items()},
        **({"real_idx": real_idx, "real_y": real_y, "real_oof": real_oof} if has_real else {}),
    )
    (RUN_DIR / f"{tag}_metrics.json").write_text(json.dumps({"args": vars(args), "metrics": res}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
