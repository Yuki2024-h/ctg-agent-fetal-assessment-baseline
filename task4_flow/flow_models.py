"""Domain-robust Flow models & on-the-fly Task 1 augmentation (strictly Task3Tool-compatible).

Every model takes ONLY (fhr_4800_filled, task2_probs_3x4800) — zero record IDs, zero UC,
zero missing_rate metadata cheat, zero phase/cadence features.
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"D:\codabench\task3_next")
from models_dl import AttentiveStatsPool, ResBlock1D  # noqa: E402


def _box_mean(x: torch.Tensor, k: int) -> torch.Tensor:
    """Exact O(T) moving average with edge-clamped pad matching uniform_filter1d(nearest)."""
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    xp = F.pad(x.unsqueeze(1), (pad_l, pad_r), mode="replicate").squeeze(1)
    cs = F.pad(xp.cumsum(dim=-1), (1, 0))
    return (cs[:, k:] - cs[:, :-k]) / float(k)


def _approx_baseline(x: torch.Tensor, win_sec: int = 120) -> torch.Tensor:
    """Fast smooth baseline via 2-pass box mean on 4s blocks (GPU-friendly, zero leakage)."""
    B, T = x.shape
    blk = x.reshape(B, T // 16, 16).mean(dim=-1)
    k = max(3, win_sec // 4)
    if k % 2 == 0:
        k += 1
    b = _box_mean(blk, k)
    b = _box_mean(b, max(3, k // 2 | 1))
    return F.interpolate(b.unsqueeze(1), size=T, mode="linear", align_corners=False).squeeze(1)


@torch.no_grad()
def task1_gpu_augment(
    x: torch.Tensor,
    seg: torch.Tensor,
    prob: float = 0.85,
    max_jitter: float = 2.5,
    max_drop: float = 0.22,
    glitch_p: float = 0.008,
) -> tuple[torch.Tensor, torch.Tensor]:
    """On-the-fly vectorized Task-1-like domain randomization on GPU during training.

    Preserves physiology while randomizing smoothing strength, RR jitter, bias, dropout gaps
    (replaced via linear-ish edge/interp approximation), and occasional octave/spike glitches.
    Also applies mild Gaussian/dropout noise to Task 2 probabilities so downstream models
    don't overfit to clean-FHR Task 2 sharpness!
    """
    B, T = x.shape
    dev = x.device
    x = x.float().clone()
    seg = seg.float().clone()

    # 1. Small time shift (+-30s) preserving early->late direction
    sh = torch.randint(-120, 121, (B,), device=dev)
    idx = (torch.arange(T, device=dev).unsqueeze(0) + sh.unsqueeze(1)).clamp(0, T - 1)
    x = torch.gather(x, 1, idx)
    seg = torch.gather(seg, 2, idx.unsqueeze(1).expand(-1, 3, -1))

    # 2. Apply exact Task 1 3.75s-window / 0.75s-stride overlap averaging randomly!
    # Matches real measured Task1Tool physics: lin_d2~0.35, ad1~0.33, err_ac1~0.95, MAE~4.4, RMSE~6.6,
    # bias +1.8+/-2.4, heavy-tailed peak glitches (|err|>10/20/40 ~ 8.8%/2.6%/0.54%), near-zero missingness!
    do = torch.rand(B, device=dev) < prob
    if do.any():
        win, stride = 15, 3
        # Exact window mean at stride 3: (B, 1596)
        wm = F.avg_pool1d(x.unsqueeze(1), kernel_size=win, stride=stride).squeeze(1)
        M = wm.shape[1]
        # Exact measured Task1Tool nonlinear transfer curve (pure sensor physics, label-free!):
        # - ref < 115 bpm (bradycardia / deep decel): Task1 collapses to ~145 bpm + high jitter (sd~15 bpm)!
        # - moderate decels/accels: shrink toward ~145 bpm (ratio ~0.50-0.73)
        # Apply probabilistically (p=0.65) so model handles BOTH real Task1Tool AND improved Task1!
        nl_mask = (torch.rand((B, 1), device=dev) < 0.65) & do.unsqueeze(1)
        if nl_mask.any():
            # Soft slope shrinkage around 145 bpm (matches measured +7.9 at 125, +2.3 at 135, -0.4 at 152, -3.5 at 175)
            wm_nl = 145.0 + 0.78 * (wm - 145.0)
            # Deep-decel / bradycardia hallucination: smooth sigmoid transition below 118 bpm -> ~145 +/- 15 bpm!
            p_fail = torch.sigmoid((118.0 - wm) / 4.0)
            fail_val = 146.0 + torch.randn_like(wm) * 14.0
            wm_nl = wm_nl * (1.0 - p_fail) + fail_val * p_fail
            # Extra jitter where FHR deviates from baseline (measured err_sd 4.6 @145 -> 8.5 @125 -> 17.5 @115)
            dev_sd = 1.5 + 0.14 * (wm - 145.0).abs()
            wm_nl = wm_nl + torch.randn_like(wm) * dev_sd * 0.65
            wm = torch.where(nl_mask, wm_nl, wm)
        # Colored AR-like window noise (conv over white noise -> ac1 ~0.95 after overlap avg!)
        wn_raw = torch.randn((B, M), device=dev)
        wn_col = _box_mean(wn_raw, 11) * 3.1
        # Sample per-record noise strength spanning clean..realcal..hard!
        scale_n = (0.25 + 1.15 * torch.rand(B, 1, device=dev)) * do.float().unsqueeze(1)
        wm_n = wm + (0.65 * wn_col * 3.5 + 0.35 * wn_raw * 2.2) * scale_n
        # Heavy-tailed glitches (double/missed peak detection in 3.75s window)
        if glitch_p > 0:
            gm = (torch.rand((B, M), device=dev) < (glitch_p * (0.5 + 1.5 * torch.rand(B, 1, device=dev)))) & do.unsqueeze(1)
            if gm.any():
                sign = torch.where(torch.rand((B, M), device=dev) < 0.5, -1.0, 1.0)
                mag = torch.empty((B, M), device=dev).exponential_(1.0 / 16.0).clamp(max=65.0)
                wm_n = torch.where(gm, wm_n + sign * mag, wm_n)
        # Per-record bias matching +1.8+/-2.4 (plus zero-centered variation for clean generalization)
        bias_c = torch.where(do.unsqueeze(1), 1.8 + torch.randn((B, 1), device=dev) * 2.6, torch.zeros((B, 1), device=dev))
        wm_n = (wm_n + bias_c).clamp(50.0, 210.0)
        # Exact overlap-add reconstruction (5 windows per 0.75s step -> piecewise-constant 3-sample steps!)
        # Vectorized via conv_transpose1d with constant ones kernel of length 15, stride 3!
        w_kern = torch.ones((1, 1, win), device=dev)
        tot = F.conv_transpose1d(wm_n.unsqueeze(1), w_kern, stride=stride).squeeze(1)
        cnt = F.conv_transpose1d(torch.ones((1, 1, M), device=dev), w_kern, stride=stride).squeeze(1).clamp(min=1.0)
        xs = tot[:, :T] / cnt[:, :T]
        if xs.shape[1] < T:
            xs = F.pad(xs, (0, T - xs.shape[1]), mode="replicate")
        x = torch.where(do.unsqueeze(1), xs, x)

    # 3. Mild amplitude jitter (+-5%) and baseline offset (+-2 bpm)
    mu = x.mean(1, keepdim=True)
    amp = 1.0 + (torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 0.05
    off = (torch.rand(B, 1, device=dev) * 2.0 - 1.0) * 2.0
    x = (x - mu) * amp + mu + off

    # 4. Occasional linear-ramp dropout gaps (rare on Task 1 @25, still handle gracefully for hard DUS!)
    gap_do = torch.rand(B, device=dev) < (prob * 0.25)
    for b_idx in torch.nonzero(gap_do, as_tuple=False).squeeze(-1).tolist():
        n_gaps = int(torch.randint(1, 3, (1,)).item())
        for _ in range(n_gaps):
            ln = int(torch.randint(12, 160, (1,)).item())
            st = int(torch.randint(0, T - ln - 1, (1,)).item())
            v0 = x[b_idx, st]
            v1 = x[b_idx, st + ln]
            x[b_idx, st : st + ln + 1] = torch.linspace(0.0, 1.0, ln + 1, device=dev) * (v1 - v0) + v0
            seg[b_idx, 0, st : st + ln + 1] = seg[b_idx, 0, st : st + ln + 1] * 0.4 + 0.6
            seg[b_idx, 1:, st : st + ln + 1] *= 0.4

    # 5. Task 2 probability softening & decel attenuation (matches real Task1Tool T2 dec collapse 0.18 -> 0.046!)
    s_do = torch.rand(B, 1, 1, device=dev) < 0.65
    temp_s = 1.0 + 0.7 * torch.rand(B, 1, 1, device=dev)
    log_p = torch.log(seg.clamp(min=1e-5))
    seg_soft = torch.softmax(log_p / temp_s, dim=1)
    seg = torch.where(s_do, seg_soft, seg)
    d_do = (torch.rand(B, 1, 1, device=dev) < 0.75).float()
    att_d = 1.0 - d_do * (0.30 + 0.50 * torch.rand(B, 1, 1, device=dev))
    att_a = 1.0 - d_do * (0.0 + 0.25 * torch.rand(B, 1, 1, device=dev))
    p_acc = seg[:, 1:2, :] * att_a
    p_dec = seg[:, 2:3, :] * att_d
    p_bas = (1.0 - p_acc - p_dec).clamp(min=0.0)
    seg = torch.cat([p_bas, p_acc, p_dec], dim=1)

    return x.clamp(50.0, 210.0), seg.clamp(0.0, 1.0)


class GpuFlowChannelizer(nn.Module):
    """Builds 18-channel 2 Hz tensors strictly from filled (B, 4800) FHR + (B, 3, 4800) Task 2 probs.

    Compatible with existing `task3_next` 18-channel models (`FastInceptionSE`, `PatchConvGRU`, `SpecResNet2D`)!
    Replaces raw valid/zero channels (degenerate after Task 1 fill_fhr) with linear-fill (|d2|<1e-3)
    and flat (|d1|<1e-4) indicators — genuine single-window Task 1 dropout signals!
    """

    @torch.no_grad()
    def forward(self, filled: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        x = filled.float()
        s = seg.float()
        B, T = x.shape

        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, unbiased=False, keepdim=True).clamp(min=2.0)

        base_fast = _approx_baseline(x, win_sec=96)
        base_slow = _approx_baseline(x, win_sec=300)
        res_slow = x - base_slow
        res_fast = x - base_fast

        d1 = F.pad(x[:, 1:] - x[:, :-1], (1, 0))
        d4 = F.pad(x[:, 4:] - x[:, :-4], (4, 0))
        d16 = F.pad(x[:, 16:] - x[:, :-16], (16, 0))
        d2 = F.pad(d1[:, 1:] - d1[:, :-1], (1, 0))

        # Local std at 15s (60) and 60s (240)
        xc = x - mu
        m15 = _box_mean(xc, 60)
        s15 = (_box_mean(xc * xc, 60) - m15 * m15).clamp(min=0.0).sqrt()
        m60 = _box_mean(xc, 240)
        s60 = (_box_mean(xc * xc, 240) - m60 * m60).clamp(min=0.0).sqrt()

        # Task-1-reconstruction-compatible validity indicators:
        # 1 - lin_d2 acts as "observed non-interpolated", flat_d1 detects zero-hold / constant fills
        non_lin = (d2.abs() >= 1e-3).float()
        flat_d1 = (d1.abs() < 1e-4).float()

        t_pos = torch.linspace(-1.0, 1.0, T, device=x.device).unsqueeze(0).expand(B, -1)

        ch = torch.stack(
            [
                (x - 140.0) / 20.0,
                (x - mu) / sd,
                res_slow / 15.0,
                res_fast / 15.0,
                torch.asinh(d1 / 1.5),
                torch.asinh(d4 / 3.0),
                torch.asinh(d16 / 6.0),
                torch.log1p(s15) - 1.5,
                torch.log1p(s60) - 1.8,
                non_lin,
                flat_d1,
                s[:, 0],
                s[:, 1],
                s[:, 2],
                t_pos,
            ],
            dim=1,
        ).clamp(-8.0, 8.0)  # (B, 15, T)

        L2 = T // 2
        a2 = ch[:, :, : L2 * 2].reshape(B, 15, L2, 2)
        mean_c = a2.mean(dim=-1)
        dip = a2[:, 2:3].amin(dim=-1)
        pk = a2[:, 2:3].amax(dim=-1)
        jmax = a2[:, 4:5].abs().amax(dim=-1)
        mean_c[:, 9] = a2[:, 9].amin(dim=-1)
        mean_c[:, 10] = a2[:, 10].amax(dim=-1)
        return torch.cat([mean_c, dip, pk, jmax], dim=1)  # (B, 18, 2400)


class Rich4HzFlow(nn.Module):
    """Full 4 Hz dual-branch ResNet-SE with explicit amplitude/variability/linear-fill context!

    Direct principled fix for official Task3PatternFusedCNN's fatal flaws:
    - Never discards mean BPM, std BPM, IQR, dynamic range, or early->late changes!
    - Preserves full 4 Hz local sharp drops & Task 2 probability entropy!
    - Uses multi-head AttentiveStatsPool instead of GlobalAveragePool1d!
    """

    def __init__(self, dropout: float = 0.30):
        super().__init__()
        self.wb1 = nn.Sequential(
            nn.Conv1d(7, 48, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.wb2 = nn.Sequential(
            ResBlock1D(48, 80, 7, stride=1, dilation=1, dropout=0.12),
            nn.MaxPool1d(2),
        )
        self.wb3 = nn.Sequential(
            ResBlock1D(80, 128, 5, stride=1, dilation=2, dropout=0.16),
            nn.MaxPool1d(2),
        )
        self.wb4 = nn.Sequential(
            ResBlock1D(128, 128, 5, stride=1, dilation=4, dropout=0.18),
        )
        self.pb1 = nn.Sequential(
            nn.Conv1d(4, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.pb2 = nn.Sequential(
            ResBlock1D(32, 64, 5, stride=1, dilation=1, dropout=0.12),
            nn.MaxPool1d(4),
        )
        self.pool = AttentiveStatsPool(192, n_heads=4)
        self.ctx_dim = 14
        self.head = nn.Sequential(
            nn.LayerNorm(192 * 6 + self.ctx_dim),
            nn.Dropout(dropout),
            nn.Linear(192 * 6 + self.ctx_dim, 160),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(160, 1),
        )

    @staticmethod
    def build_inputs(filled: torch.Tensor, seg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = filled.float()
        s = seg.float()
        B, T = x.shape
        mu = x.mean(1, keepdim=True)
        sd = x.std(1, unbiased=False, keepdim=True).clamp(min=2.0)
        d1 = F.pad(x[:, 1:] - x[:, :-1], (1, 0))
        d4 = F.pad(x[:, 4:] - x[:, :-4], (4, 0))
        d16 = F.pad(x[:, 16:] - x[:, :-16], (16, 0))
        d2 = F.pad(d1[:, 1:] - d1[:, :-1], (1, 0))
        lin = (d2.abs() < 1e-3).float()
        flat = (d1.abs() < 1e-4).float()
        wb = torch.stack(
            [
                (x - 140.0) / 20.0,
                (x - mu) / sd,
                torch.asinh(d1 / 1.5),
                torch.asinh(d4 / 3.0),
                torch.asinh(d16 / 6.0),
                lin,
                flat,
            ],
            dim=1,
        ).clamp(-8.0, 8.0)
        ent = -(s.clamp(min=1e-6) * torch.log(s.clamp(min=1e-6))).sum(dim=1, keepdim=True)
        pb = torch.cat([s, ent], dim=1)

        # High-signal global clinical context (purely from filled FHR + Task 2 probs!)
        b5 = x.reshape(B, T // 20, 20).mean(-1)
        b5_s, _ = torch.sort(b5, dim=1)
        t3b3_5s = b5_s[:, -3:].mean(1) - b5_s[:, :3].mean(1)
        b60 = x.reshape(B, T // 240, 240)
        sd60 = b60.std(-1, unbiased=False)
        q75 = torch.quantile(x, 0.75, dim=1)
        q25 = torch.quantile(x, 0.25, dim=1)
        q95 = torch.quantile(x, 0.95, dim=1)
        q05 = torch.quantile(x, 0.05, dim=1)
        ctx = torch.stack(
            [
                (mu.squeeze(1) - 140.0) / 15.0,
                torch.log1p(sd.squeeze(1)) - 2.0,
                torch.log1p((q75 - q25).clamp(min=0.0)) - 2.0,
                torch.log1p((q95 - q05).clamp(min=0.0)) - 3.0,
                torch.log1p(t3b3_5s.clamp(min=0.0)) - 3.0,
                torch.log1p(sd60.amax(1)) - 2.0,
                torch.log1p(sd60.std(1, unbiased=False)) - 1.0,
                lin.mean(1),
                flat.mean(1),
                torch.log1p(d1.abs().mean(1)),
                torch.log1p(x[:, 2400:].std(1, unbiased=False)) - torch.log1p(x[:, :2400].std(1, unbiased=False)),
                (x[:, 2400:].mean(1) - x[:, :2400].mean(1)) / 15.0,
                s[:, 1].mean(1),
                s[:, 2].mean(1),
            ],
            dim=1,
        ).clamp(-8.0, 8.0)
        return wb, pb, ctx

    def forward(self, filled: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        wb, pb, ctx = self.build_inputs(filled, seg)
        w = self.wb4(self.wb3(self.wb2(self.wb1(wb))))
        p = self.pb2(self.pb1(pb))
        if p.shape[-1] != w.shape[-1]:
            p = F.interpolate(p, size=w.shape[-1], mode="linear", align_corners=False)
        f = self.pool(torch.cat([w, p], dim=1))
        return self.head(torch.cat([f, ctx], dim=1)).squeeze(-1)


def pairwise_auc_loss(logits: torch.Tensor, targets: torch.Tensor, max_pairs: int = 2048) -> torch.Tensor:
    pos = logits[targets > 0.5]
    neg = logits[targets <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    if diff.numel() > max_pairs:
        idx = torch.randint(0, diff.numel(), (max_pairs,), device=logits.device)
        diff = diff.reshape(-1)[idx]
    return F.softplus(-diff).mean()
