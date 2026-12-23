"""Diverse modern deep architectures for 20-min / 30-min FHR fetal risk classification.

Families:
1. MSResNetSEBiGRU: Multi-scale dilated ResNet1D + Squeeze-Excitation + BiGRU + Gated Attention + Half-window Stats
2. InceptionTimeSE: Classic SOTA parallel multi-kernel Inception1D + SE + Multi-quantile/Mean/Std/Max/Quarter pooling
3. ConvNeXtTransformer: Large-kernel depthwise ConvNeXt-1D stem -> Pre-LN Transformer encoder with temporal pos-emb
4. SpecResNet2D: GPU STFT multi-channel time-frequency 2D ResNet-SE (orthogonal inductive bias!)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1,
                 dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout1d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.skip(x), inplace=True)


class AttentiveStatsPool(nn.Module):
    """Multi-head attentive pooling over time (returns mean, std, and max summaries)."""
    def __init__(self, ch: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.attn = nn.Sequential(
            nn.Conv1d(ch, ch // 2, 1),
            nn.Tanh(),
            nn.Conv1d(ch // 2, n_heads, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, C, T = x.shape
        w = self.attn(x).softmax(dim=-1)  # (B, H, T)
        # Split channels across heads
        ch_h = C // self.n_heads
        xh = x.view(B, self.n_heads, ch_h, T)
        mu = (w.unsqueeze(2) * xh).sum(dim=-1)  # (B, H, ch_h)
        var = (w.unsqueeze(2) * (xh - mu.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=1e-5)
        att_mu = mu.reshape(B, C)
        att_sd = var.sqrt().reshape(B, C)
        g_mu = x.mean(dim=-1)
        g_sd = x.std(dim=-1, unbiased=False)
        g_mx = x.amax(dim=-1)
        # Early vs late half mean to preserve temporal progression (0-10 vs 10-20)
        mid = T // 2
        h0 = x[:, :, :mid].mean(dim=-1)
        h1 = x[:, :, mid:].mean(dim=-1)
        return torch.cat([att_mu, att_sd, g_mu, g_sd, g_mx, h1 - h0], dim=1)


class MSResNetSEBiGRU(nn.Module):
    def __init__(self, in_ch: int = 18, base: int = 64, dropout: float = 0.25, tab_dim: int = 0):
        super().__init__()
        # Multi-scale stem (fine 2Hz, medium, slow)
        self.s1 = nn.Conv1d(in_ch, base // 2, 5, stride=2, padding=2, bias=False)
        self.s2 = nn.Conv1d(in_ch, base // 2, 15, stride=2, padding=7, bias=False)
        self.sbn = nn.BatchNorm1d(base)

        self.stage1 = nn.Sequential(
            ResBlock1D(base, base, kernel_size=7, stride=1, dilation=1, dropout=0.10),
            ResBlock1D(base, base, kernel_size=5, stride=2, dilation=2, dropout=0.12),
        )
        self.stage2 = nn.Sequential(
            ResBlock1D(base, base * 2, kernel_size=7, stride=2, dilation=1, dropout=0.15),
            ResBlock1D(base * 2, base * 2, kernel_size=5, stride=1, dilation=2, dropout=0.15),
            ResBlock1D(base * 2, base * 2, kernel_size=5, stride=2, dilation=4, dropout=0.15),
        )
        self.stage3 = nn.Sequential(
            ResBlock1D(base * 2, base * 3, kernel_size=5, stride=2, dilation=1, dropout=0.18),
            ResBlock1D(base * 3, base * 3, kernel_size=3, stride=1, dilation=2, dropout=0.18),
        )
        # Length now: 2400 -> 1200 -> 600 -> 300 -> 150 -> 75 tokens (each ~16s)
        d = base * 3
        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.norm = nn.LayerNorm(d)
        self.pool = AttentiveStatsPool(d, n_heads=4)
        p_dim = d * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim),
                nn.Dropout(0.30),
                nn.Linear(tab_dim, 192),
                nn.SiLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(192, 96),
                nn.SiLU(inplace=True),
            )
            p_dim += 96
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim),
            nn.Dropout(dropout),
            nn.Linear(p_dim, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.s1(x), self.s2(x)], dim=1)
        h = F.silu(self.sbn(h), inplace=True)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        seq = h.transpose(1, 2)  # (B, T', d)
        out, _ = self.gru(seq)
        seq = self.norm(seq + out)
        return self.pool(seq.transpose(1, 2))

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.encode(x)
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)


class InceptionModule1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 32, bottleneck: int = 32, dropout: float = 0.12):
        super().__init__()
        self.bottle = nn.Conv1d(in_ch, bottleneck, 1, bias=False) if in_ch > bottleneck else nn.Identity()
        b_ch = bottleneck if in_ch > bottleneck else in_ch
        self.b1 = nn.Conv1d(b_ch, out_ch, 5, padding=2, bias=False)
        self.b2 = nn.Conv1d(b_ch, out_ch, 11, padding=5, bias=False)
        self.b3 = nn.Conv1d(b_ch, out_ch, 23, padding=11, bias=False)
        self.b4 = nn.Conv1d(b_ch, out_ch, 45, padding=22, bias=False)
        self.b5 = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, out_ch, 1, bias=False))
        tot = out_ch * 5
        self.bn = nn.BatchNorm1d(tot)
        self.se = SEBlock1D(tot)
        self.drop = nn.Dropout1d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottle(x)
        h = torch.cat([self.b1(z), self.b2(z), self.b3(z), self.b4(z), self.b5(x)], dim=1)
        return F.silu(self.se(self.drop(self.bn(h))), inplace=True)


class InceptionTimeSE(nn.Module):
    def __init__(self, in_ch: int = 18, filters: int = 32, dropout: float = 0.30, tab_dim: int = 0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 48, 7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(inplace=True),
        )
        # Length: 2400 -> 600
        d = filters * 5
        self.inc1 = InceptionModule1D(48, filters, 32, 0.12)
        self.inc2 = InceptionModule1D(d, filters, 40, 0.12)
        self.inc3 = InceptionModule1D(d, filters, 40, 0.12)
        self.skip1 = nn.Sequential(nn.Conv1d(48, d, 1, bias=False), nn.BatchNorm1d(d))
        self.down1 = nn.MaxPool1d(2)  # -> 300

        self.inc4 = InceptionModule1D(d, filters, 48, 0.15)
        self.inc5 = InceptionModule1D(d, filters, 48, 0.15)
        self.inc6 = InceptionModule1D(d, filters, 48, 0.15)
        self.down2 = nn.MaxPool1d(2)  # -> 150

        self.inc7 = InceptionModule1D(d, filters, 48, 0.18)
        self.inc8 = InceptionModule1D(d, filters, 48, 0.18)
        self.pool = AttentiveStatsPool(d, n_heads=4)
        p_dim = d * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim),
                nn.Dropout(0.30),
                nn.Linear(tab_dim, 160),
                nn.SiLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(160, 80),
                nn.SiLU(inplace=True),
            )
            p_dim += 80
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim),
            nn.Dropout(dropout),
            nn.Linear(p_dim, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        h0 = self.stem(x)
        h = self.inc3(self.inc2(self.inc1(h0))) + self.skip1(h0)
        h1 = self.down1(h)
        h = self.inc6(self.inc5(self.inc4(h1))) + h1
        h2 = self.down2(h)
        h = self.inc8(self.inc7(h2)) + h2
        feat = self.pool(h)
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 11, drop_path: float = 0.08):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 3)
        self.pw2 = nn.Linear(dim * 3, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))
        self.drop_p = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.dw(x).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        h = (h * self.gamma).transpose(1, 2)
        if self.training and self.drop_p > 0:
            keep = 1.0 - self.drop_p
            mask = (torch.rand(x.size(0), 1, 1, device=x.device, dtype=x.dtype) < keep).to(x.dtype) / keep
            h = h * mask
        return res + h


class ConvNeXtTransformer(nn.Module):
    def __init__(self, in_ch: int = 18, dim: int = 128, n_layers: int = 3, dropout: float = 0.25, tab_dim: int = 0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, 8, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            ConvNeXtBlock1D(64, 15, 0.05),
            nn.Conv1d(64, dim, 5, stride=5, padding=2, bias=False),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            ConvNeXtBlock1D(dim, 11, 0.08),
            ConvNeXtBlock1D(dim, 11, 0.08),
        )
        # 2400 -> 600 -> 120 tokens (10-sec patches!) or 3600 -> 180 tokens for 30-min!
        self.max_len = 256
        self.pos = nn.Parameter(torch.randn(1, self.max_len, dim) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentiveStatsPool(dim, n_heads=4)
        p_dim = dim + dim * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim),
                nn.Dropout(0.30),
                nn.Linear(tab_dim, 160),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(160, 80),
                nn.GELU(),
            )
            p_dim += 80
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim),
            nn.Dropout(dropout),
            nn.Linear(p_dim, 160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 1),
        )

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)  # (B, T, D)
        B, T, D = h.shape
        pos = self.pos[:, :T] if T <= self.max_len else F.interpolate(
            self.pos.transpose(1, 2), size=T, mode="linear", align_corners=False
        ).transpose(1, 2)
        h = h + pos
        cls = self.cls.expand(B, -1, -1)
        h = self.norm(self.tr(torch.cat([cls, h], dim=1)))
        feat = torch.cat([h[:, 0], self.pool(h[:, 1:].transpose(1, 2))], dim=1)
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.15):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.se_fc = nn.Sequential(nn.Linear(out_ch, max(out_ch // 4, 8)), nn.SiLU(), nn.Linear(max(out_ch // 4, 8), out_ch), nn.Sigmoid())
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.drop(self.c2(h)))
        w = self.se_fc(h.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return F.silu(h * w + self.skip(x), inplace=True)


class SpecResNet2D(nn.Module):
    """Multi-channel GPU STFT spectrogram 2D ResNet-SE fused with temporal envelope branch."""
    def __init__(self, in_ch: int = 18, spec_chs: tuple[int, ...] = (0, 2, 4, 13), tab_dim: int = 0, dropout: float = 0.30):
        super().__init__()
        self.spec_chs = spec_chs
        self.register_buffer("win64", torch.hann_window(64))
        self.register_buffer("win128", torch.hann_window(128))
        # Input 2D channels: len(spec_chs) * 2 (short + long STFT)
        c2d = len(spec_chs) * 2
        self.net2d = nn.Sequential(
            nn.Conv2d(c2d, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            ResBlock2D(32, 48, stride=2, dropout=0.10),
            ResBlock2D(48, 80, stride=2, dropout=0.15),
            ResBlock2D(80, 128, stride=2, dropout=0.18),
            ResBlock2D(128, 160, stride=2, dropout=0.20),
        )
        # Parallel lightweight 1D summary branch for exact absolute bpm/missingness/task2 levels
        self.br1d = nn.Sequential(
            nn.Conv1d(in_ch, 48, 9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(inplace=True),
            ResBlock1D(48, 64, 7, stride=4, dropout=0.12),
            ResBlock1D(64, 96, 5, stride=2, dropout=0.15),
        )
        p_dim = 160 * 3 + 96 * 3
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim),
                nn.Dropout(0.30),
                nn.Linear(tab_dim, 160),
                nn.SiLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(160, 80),
                nn.SiLU(inplace=True),
            )
            p_dim += 80
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim),
            nn.Dropout(dropout),
            nn.Linear(p_dim, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )

    def _spec(self, sig: torch.Tensor) -> torch.Tensor:
        # sig: (B, K, T) -> float32 for cuFFT stability under AMP
        B, K, T = sig.shape
        flat = sig.float().reshape(B * K, T)
        s1 = torch.stft(flat, n_fft=64, hop_length=16, window=self.win64, return_complex=True).abs()
        s1 = torch.log1p(s1).reshape(B, K, 33, -1)[:, :, :32, :]
        s2 = torch.stft(flat, n_fft=128, hop_length=16, window=self.win128, return_complex=True).abs()
        s2 = torch.log1p(s2).reshape(B, K, 65, -1)[:, :, :64, :]
        # Pool freq of s2 by 2 so both share (32, T')
        s2 = F.avg_pool2d(s2, kernel_size=(2, 1))
        min_t = min(s1.size(-1), s2.size(-1))
        return torch.cat([s1[:, :, :, :min_t], s2[:, :, :, :min_t]], dim=1)

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        sp = self._spec(x[:, self.spec_chs, :]).to(x.dtype)
        h2 = self.net2d(sp)  # (B, 160, F', T')
        # Preserve time-half info too!
        mid = max(1, h2.size(-1) // 2)
        f2 = torch.cat([h2.mean(dim=(2, 3)), h2.amax(dim=(2, 3)), h2[:, :, :, mid:].mean(dim=(2, 3)) - h2[:, :, :, :mid].mean(dim=(2, 3))], dim=1)
        h1 = self.br1d(x)
        m1 = h1.size(-1) // 2
        f1 = torch.cat([h1.mean(-1), h1.std(-1, unbiased=False), h1[:, :, m1:].mean(-1) - h1[:, :, :m1].mean(-1)], dim=1)
        feat = torch.cat([f2, f1], dim=1)
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)


def build_model(arch: str, in_ch: int = 18, tab_dim: int = 0) -> nn.Module:
    if arch == "resnet_gru":
        return MSResNetSEBiGRU(in_ch=in_ch, base=64, tab_dim=tab_dim)
    if arch == "fast_resnet_gru":
        return FastMSResNetGRU(in_ch=in_ch, base=48, tab_dim=tab_dim)
    if arch == "inception":
        return InceptionTimeSE(in_ch=in_ch, filters=32, tab_dim=tab_dim)
    if arch == "fast_inception":
        return FastInceptionSE(in_ch=in_ch, filters=24, tab_dim=tab_dim)
    if arch == "convnext_tr":
        return ConvNeXtTransformer(in_ch=in_ch, dim=128, n_layers=3, tab_dim=tab_dim)
    if arch == "spec2d":
        return SpecResNet2D(in_ch=in_ch, tab_dim=tab_dim)
    if arch == "patch_mlp_gru":
        return PatchConvGRU(in_ch=in_ch, dim=160, tab_dim=tab_dim)
    raise ValueError(f"Unknown arch: {arch}")


class FastMSResNetGRU(nn.Module):
    """4x faster multi-scale ResNet-SE-BiGRU (stride-4 multi-kernel stem preserves sharp dips via max+avg)."""
    def __init__(self, in_ch: int = 18, base: int = 48, dropout: float = 0.28, tab_dim: int = 0):
        super().__init__()
        self.s1 = nn.Conv1d(in_ch, base // 2, 5, stride=4, padding=2, bias=False)
        self.s2 = nn.Conv1d(in_ch, base // 2, 13, stride=4, padding=6, bias=False)
        self.s3 = nn.Sequential(nn.MaxPool1d(4, stride=4), nn.Conv1d(in_ch, base // 2, 1, bias=False))
        c0 = (base // 2) * 3
        self.sbn = nn.BatchNorm1d(c0)
        self.stage1 = nn.Sequential(
            ResBlock1D(c0, base * 2, kernel_size=7, stride=2, dilation=1, dropout=0.12),
            ResBlock1D(base * 2, base * 2, kernel_size=5, stride=1, dilation=2, dropout=0.15),
        )
        self.stage2 = nn.Sequential(
            ResBlock1D(base * 2, base * 3, kernel_size=5, stride=2, dilation=1, dropout=0.16),
            ResBlock1D(base * 3, base * 3, kernel_size=3, stride=1, dilation=2, dropout=0.18),
            ResBlock1D(base * 3, base * 3, kernel_size=3, stride=2, dilation=1, dropout=0.18),
        )
        # 2400 -> 600 -> 300 -> 150 -> 75 tokens (16s each!)
        d = base * 3
        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.22)
        self.norm = nn.LayerNorm(d)
        self.pool = AttentiveStatsPool(d, n_heads=4)
        p_dim = d * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim), nn.Dropout(0.35), nn.Linear(tab_dim, 192), nn.SiLU(inplace=True),
                nn.Dropout(0.28), nn.Linear(192, 96), nn.SiLU(inplace=True),
            )
            p_dim += 96
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim), nn.Dropout(dropout), nn.Linear(p_dim, 192), nn.SiLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(192, 1),
        )

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        h = F.silu(self.sbn(torch.cat([self.s1(x), self.s2(x), self.s3(x)], dim=1)), inplace=True)
        h = self.stage2(self.stage1(h))
        seq = h.transpose(1, 2)
        out, _ = self.gru(seq)
        seq = self.norm(seq + out)
        feat = self.pool(seq.transpose(1, 2))
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)


class FastInceptionSE(nn.Module):
    """Fast InceptionTime-SE with stride-6 stem (3s tokens) + multi-scale parallel kernels."""
    def __init__(self, in_ch: int = 18, filters: int = 24, dropout: float = 0.30, tab_dim: int = 0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 48, 9, stride=6, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(inplace=True),
        )
        # 2400 -> 400
        d = filters * 5
        self.inc1 = InceptionModule1D(48, filters, 24, 0.12)
        self.inc2 = InceptionModule1D(d, filters, 32, 0.15)
        self.skip1 = nn.Sequential(nn.Conv1d(48, d, 1, bias=False), nn.BatchNorm1d(d))
        self.down1 = nn.MaxPool1d(2)  # 200
        self.inc3 = InceptionModule1D(d, filters, 32, 0.15)
        self.inc4 = InceptionModule1D(d, filters, 32, 0.18)
        self.down2 = nn.MaxPool1d(2)  # 100
        self.inc5 = InceptionModule1D(d, filters, 32, 0.18)
        self.inc6 = InceptionModule1D(d, filters, 32, 0.20)
        self.pool = AttentiveStatsPool(d, n_heads=4)
        p_dim = d * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim), nn.Dropout(0.35), nn.Linear(tab_dim, 160), nn.SiLU(inplace=True),
                nn.Dropout(0.28), nn.Linear(160, 80), nn.SiLU(inplace=True),
            )
            p_dim += 80
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim), nn.Dropout(dropout), nn.Linear(p_dim, 160), nn.SiLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(160, 1),
        )

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        h0 = self.stem(x)
        h = self.inc2(self.inc1(h0)) + self.skip1(h0)
        h1 = self.down1(h)
        h = self.inc4(self.inc3(h1)) + h1
        h2 = self.down2(h)
        h = self.inc6(self.inc5(h2)) + h2
        feat = self.pool(h)
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)


class PatchConvGRU(nn.Module):
    """Exact intra-patch distributional statistics (mean, std, min, max, q-diff) over 10s patches + Conv + BiGRU."""
    def __init__(self, in_ch: int = 18, patch: int = 20, dim: int = 160, dropout: float = 0.30, tab_dim: int = 0):
        super().__init__()
        self.patch = patch  # 20 samples @ 2Hz = 10 seconds!
        # Per-patch stats: mean, std, max, min -> 4 * in_ch = 72 dims!
        self.in_proj = nn.Sequential(
            nn.Linear(in_ch * 4, dim),
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
        )
        # Local conv over patches + fine raw Conv branch!
        self.fine = nn.Sequential(
            nn.Conv1d(in_ch, 48, 7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 64, 7, stride=5, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        self.merge = nn.Sequential(
            nn.Conv1d(dim + 64, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(inplace=True),
            ResBlock1D(dim, dim, 5, dilation=1, dropout=0.18),
            ResBlock1D(dim, dim, 5, dilation=2, dropout=0.18),
        )
        self.gru = nn.GRU(dim, dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentiveStatsPool(dim, n_heads=4)
        p_dim = dim * 6
        self.tab_dim = tab_dim
        if tab_dim > 0:
            self.tab_net = nn.Sequential(
                nn.LayerNorm(tab_dim), nn.Dropout(0.35), nn.Linear(tab_dim, 160), nn.SiLU(inplace=True),
                nn.Dropout(0.28), nn.Linear(160, 80), nn.SiLU(inplace=True),
            )
            p_dim += 80
        self.head = nn.Sequential(
            nn.LayerNorm(p_dim), nn.Dropout(dropout), nn.Linear(p_dim, 192), nn.SiLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(192, 1),
        )

    def forward(self, x: torch.Tensor, tab: torch.Tensor | None = None) -> torch.Tensor:
        B, C, T = x.shape
        n_p = T // self.patch
        xp = x[:, :, : n_p * self.patch].reshape(B, C, n_p, self.patch)
        ps = torch.cat([xp.mean(-1), xp.std(-1, unbiased=False), xp.amax(-1), xp.amin(-1)], dim=1)  # (B, 4C, n_p)
        hp = self.in_proj(ps.transpose(1, 2)).transpose(1, 2)
        hf = self.fine(x[:, :, : n_p * self.patch])
        if hf.shape[-1] != hp.shape[-1]:
            hf = F.interpolate(hf, size=hp.shape[-1], mode="linear", align_corners=False)
        h = self.merge(torch.cat([hp, hf], dim=1))
        seq = h.transpose(1, 2)
        out, _ = self.gru(seq)
        seq = self.norm(seq + out)
        feat = self.pool(seq.transpose(1, 2))
        if self.tab_dim > 0 and tab is not None:
            feat = torch.cat([feat, self.tab_net(tab)], dim=1)
        return self.head(feat).squeeze(-1)
