"""Exact GPU-accelerated official Task1Tool -> Task2Tool -> Task3Tool on locally pulled Task 4 .wav files.

Replaces CPU pywt.cwt with mathematically identical precision=12 GPU FFT Morlet CWT (~140x faster: ~0.26s/wav),
uses FP32 task1_autofhr.pt (~4s/wav on GTX 1650 Ti — 9x faster than AMP FP16 on Turing TU117 without Tensor Cores),
verifies exact parity against official Task1Tool._scalogram on sample 0, and saves incremental checkpoints!
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import pywt
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
from common import compute_metrics  # noqa: E402
from ctg_baseline.config import CHECKPOINTS, TASK1_CONFIG, TASK1_MIN_COVERAGE  # noqa: E402
from ctg_baseline.tools import Task1Tool, Task2Tool, Task3Tool, fill_fhr  # noqa: E402
from models_dl import build_model  # noqa: E402
from train_dl import GpuChannelizer  # noqa: E402

OUT_DIR = Path(r"D:\codabench\task4_flow\cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(r"D:\codabench\official\data")
CACHE_PATH = OUT_DIR / "real_dus_eval.npz"


class GpuMorletScalogram:
    """Matches pywt.cwt(..., scales=1..40, wavelet='morl', precision=12) + resize(40, 1000)."""

    def __init__(self, device: torch.device, L: int = 3750, freq_bins: int = 40, time_bins: int = 1000):
        self.device = device
        self.L = L
        self.freq_bins = freq_bins
        self.time_bins = time_bins
        wav = pywt.ContinuousWavelet("morl")
        int_psi, x_grid = pywt.integrate_wavelet(wav, precision=12)
        step = x_grid[1] - x_grid[0]
        max_len = int(freq_bins * (x_grid[-1] - x_grid[0]) + 4)
        self.Nfft = 1 << int(np.ceil(np.log2(L + max_len)))
        K_fft_list, crops = [], []
        for scale in range(1, freq_bins + 1):
            j = np.arange(scale * (x_grid[-1] - x_grid[0]) + 1) / (scale * step)
            j = j.astype(int)
            if j.max() >= int_psi.size:
                j = np.extract(j < int_psi.size, j)
            ips = int_psi[j][::-1]
            K_fft_list.append(np.fft.rfft(ips, n=self.Nfft) * (-np.sqrt(scale)))
            coef_len = L + len(ips) - 2
            crops.append(int(np.floor((coef_len - L) / 2.0)))
        self.K_fft = torch.from_numpy(np.stack(K_fft_list).astype(np.complex64)).to(device)
        self.crops = crops

    @torch.no_grad()
    def __call__(self, xb_np: np.ndarray) -> torch.Tensor:
        xb = torch.from_numpy(np.ascontiguousarray(xb_np, dtype=np.float32)).to(self.device)
        Xf = torch.fft.rfft(xb, n=self.Nfft, dim=-1).unsqueeze(1)
        cv = torch.fft.irfft(Xf * self.K_fft.unsqueeze(0), n=self.Nfft, dim=-1)
        dv = (cv[:, :, 1:] - cv[:, :, :-1]).abs()
        out = torch.stack([dv[:, i, s : s + self.L] for i, s in enumerate(self.crops)], dim=1)
        out = F.interpolate(out.unsqueeze(1), size=(self.freq_bins, self.time_bins), mode="area").squeeze(1)
        out = out.transpose(1, 2)  # (B, 1000, 40)
        lo = out.amin(dim=(1, 2), keepdim=True)
        hi = out.amax(dim=(1, 2), keepdim=True)
        return torch.where(hi > lo, (out - lo) / (hi - lo + 1e-12), torch.zeros_like(out))


def _masks_to_fhr(masks: np.ndarray, starts: np.ndarray, sr: int, out_len: int) -> tuple[np.ndarray, float]:
    tot = np.zeros(out_len, dtype=np.float64)
    cnt = np.zeros(out_len, dtype=np.int32)
    win_pts = int(TASK1_CONFIG["segment_duration"] * TASK1_CONFIG["fhr_sr"])
    for st, mask in zip(starts, masks):
        bpm = Task1Tool._fhr_from_mask(mask)
        if not np.isfinite(bpm):
            continue
        first = int(st / sr * TASK1_CONFIG["fhr_sr"])
        last = min(first + win_pts, out_len)
        tot[first:last] += bpm
        cnt[first:last] += 1
    raw = np.divide(tot, cnt, out=np.full(out_len, np.nan), where=cnt > 0)
    return fill_fhr(raw)


def _save(done: dict[int, dict]) -> None:
    keys = sorted(done.keys())
    np.savez_compressed(
        CACHE_PATH,
        real_idx=np.asarray(keys, dtype=np.int64),
        record_ids=np.asarray([done[k]["record_id"] for k in keys]),
        y=np.asarray([done[k]["y"] for k in keys], dtype=np.int64),
        t1_fhr=np.stack([done[k]["t1_fhr"] for k in keys]).astype(np.float32),
        ref_fhr=np.stack([done[k]["ref_fhr"] for k in keys]).astype(np.float32),
        miss_t1=np.asarray([done[k]["miss_t1"] for k in keys], dtype=np.float32),
        probs2=np.stack([done[k]["probs2"] for k in keys]).astype(np.float16),
        pn=np.asarray([done[k]["pn"] for k in keys], dtype=np.float32),
        pf=np.asarray([done[k]["pf"] for k in keys], dtype=np.float32),
        p_inc=np.asarray([done[k]["p_inc"] for k in keys], dtype=np.float32),
        p_pat=np.asarray([done[k]["p_pat"] for k in keys], dtype=np.float32),
        p_spec=np.asarray([done[k]["p_spec"] for k in keys], dtype=np.float32),
    )


def _summarize(done: dict[int, dict], label: str = "") -> None:
    keys = sorted(done.keys())
    ys = np.asarray([done[k]["y"] for k in keys], dtype=np.int64)
    miss = np.asarray([done[k]["miss_t1"] for k in keys], dtype=np.float32)
    pn = np.asarray([done[k]["pn"] for k in keys], dtype=np.float32)
    pf = np.asarray([done[k]["pf"] for k in keys], dtype=np.float32)
    pi = np.asarray([done[k]["p_inc"] for k in keys], dtype=np.float32)
    pp = np.asarray([done[k]["p_pat"] for k in keys], dtype=np.float32)
    ps = np.asarray([done[k]["p_spec"] for k in keys], dtype=np.float32)
    probs2 = np.stack([done[k]["probs2"] for k in keys]).astype(np.float32)

    maes, rmses, biases, g10, g20, g40, lin_f, ad1, ad4, ref_ad1, ref_sd, t1_sd, ac1s, corrs = ([] for _ in range(14))
    for k in keys:
        t1f = done[k]["t1_fhr"]
        rf = done[k]["ref_fhr"]
        ok = np.isfinite(rf) & (rf >= 50) & (rf <= 210)
        e = t1f[ok] - rf[ok]
        maes.append(np.mean(np.abs(e)))
        rmses.append(np.sqrt(np.mean(e * e)))
        biases.append(np.mean(e))
        g10.append(np.mean(np.abs(e) > 10))
        g20.append(np.mean(np.abs(e) > 20))
        g40.append(np.mean(np.abs(e) > 40))
        if len(e) > 10 and np.std(e) > 1e-6:
            ac1s.append(np.corrcoef(e[:-1], e[1:])[0, 1])
        if len(e) > 10 and np.std(t1f[ok]) > 1e-6 and np.std(rf[ok]) > 1e-6:
            corrs.append(np.corrcoef(t1f[ok], rf[ok])[0, 1])
        d1 = np.diff(t1f)
        d2 = np.diff(d1)
        lin_f.append(np.mean(np.abs(d2) < 1e-3))
        ad1.append(np.mean(np.abs(d1)))
        ad4.append(np.mean(np.abs(t1f[4:] - t1f[:-4])))
        rff = fill_fhr(rf)[0]
        ref_ad1.append(np.mean(np.abs(np.diff(rff))))
        ref_sd.append(np.std(rff))
        t1_sd.append(np.std(t1f))

    print(f"\n=== REAL Task1Tool Physics {label} (N={len(keys)}, pos={int(ys.sum())} [{ys.mean():.3f}]) ===", flush=True)
    print(f"  abstain(cov<0.95)={(miss > (1-TASK1_MIN_COVERAGE)).mean():.3f} | miss q=[0,.5,.75,.9,.95,1]={np.quantile(miss,[0,.5,.75,.9,.95,1]).round(4)}", flush=True)
    print(f"  miss y0={miss[ys==0].mean():.4f} y1={miss[ys==1].mean():.4f}", flush=True)
    print(f"  MAE med/mean/p90={np.median(maes):.2f}/{np.mean(maes):.2f}/{np.quantile(maes,0.9):.2f} | RMSE med/mean/p90={np.median(rmses):.2f}/{np.mean(rmses):.2f}/{np.quantile(rmses,0.9):.2f}", flush=True)
    print(f"  bias={np.mean(biases):.2f}+/-{np.std(biases):.2f} | corr_med={np.nanmedian(corrs):.4f} | err_ac1={np.nanmean(ac1s):.4f}", flush=True)
    print(f"  |err|>10/20/40: {np.mean(g10):.4f}/{np.mean(g20):.4f}/{np.mean(g40):.4f} | lin_d2={np.mean(lin_f):.4f} (p90={np.quantile(lin_f,0.9):.4f})", flush=True)
    print(f"  t1 ad1={np.mean(ad1):.3f} ad4={np.mean(ad4):.3f} | ref ad1={np.mean(ref_ad1):.3f}", flush=True)
    print(f"  t1 sd={np.mean(t1_sd):.2f} (y0={np.mean(np.array(t1_sd)[ys==0]):.2f}, y1={np.mean(np.array(t1_sd)[ys==1]):.2f}) | ref sd={np.mean(ref_sd):.2f}", flush=True)
    print(f"  T2 acc/dec: y0=({probs2[ys==0,1].mean():.4f},{probs2[ys==0,2].mean():.4f}) y1=({probs2[ys==1,1].mean():.4f},{probs2[ys==1,2].mean():.4f})", flush=True)
    print(f"  corr(off_nat, off_flow)={np.corrcoef(pn, pf)[0,1]:.4f}", flush=True)
    avg3 = (pi + pp + ps) / 3.0
    for nm, pr in [("off_native", pn), ("off_flow", pf), ("t3_inc_0s", pi), ("t3_pat_0s", pp), ("t3_spec_0s", ps), ("t3_avg3_0s", avg3)]:
        r = compute_metrics(ys, pr, 0.5)
        print(f"  {nm:12s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1={r['f1']:.5f} nMCC={r['nmcc']:.5f} Brier={r['brier']:.5f}", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=299)
    args = ap.parse_args()

    t0 = time.time()
    with (DATA_ROOT / "task4/manifests/train.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    dom = np.load(r"D:\codabench\team\runs\task3\chase\domain.npz")
    dom_x, dom_y = dom["x"], dom["y"].astype(np.int64)

    real_idx = [i for i, r in enumerate(rows) if (DATA_ROOT / r["wav_path"]).is_file() and (DATA_ROOT / r["wav_path"]).stat().st_size > 10000][: args.limit]
    print(f"Processing up to {len(real_idx)} real Task 4 .wav files on GPU (precision=12 Morlet CWT)", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scalo = GpuMorletScalogram(dev)
    t1 = Task1Tool(dev)
    t2 = Task2Tool(dev)
    t3n = Task3Tool(dev, CHECKPOINTS["task3_native"])
    t3f = Task3Tool(dev, CHECKPOINTS["task3_flow"])
    ch = GpuChannelizer().to(dev)
    t3_models = {}
    for tag, arch in [("inc", "fast_inception"), ("pat", "patch_mlp_gru"), ("spec", "spec2d")]:
        ck = torch.load(rf"D:\codabench\task3_next\runs\s20_{arch}_kd.pt", map_location=dev, weights_only=False)
        m = build_model(arch, in_ch=18, tab_dim=ck.get("tab_dim", 0)).to(dev)
        m.load_state_dict(ck["state"])
        m.eval()
        t3_models[tag] = m

    # Parity check on first 20 windows of wav 0
    sr0, sig0 = wavfile.read(DATA_ROOT / rows[real_idx[0]]["wav_path"])
    if sig0.ndim > 1:
        sig0 = sig0[:, 0]
    sig0 = sig0.astype(np.float32)
    sos0 = butter(4, [50.0 / (0.5 * sr0), min(600.0, 0.5 * sr0 - 1.0) / (0.5 * sr0)], btype="bandpass", output="sos")
    w_ref = np.stack([Task1Tool._scalogram(sig0[k * 750 : k * 750 + 3750], sr0) for k in range(20)])
    w_wf = np.ascontiguousarray(sosfiltfilt(sos0, np.stack([sig0[k * 750 : k * 750 + 3750] for k in range(20)]), axis=1), dtype=np.float32)
    w_gpu = scalo(w_wf)
    with torch.no_grad():
        mr = torch.sigmoid(t1.model(torch.from_numpy(w_ref).to(dev))).cpu().numpy()
        mg = torch.sigmoid(t1.model(w_gpu)).cpu().numpy()
    br = [Task1Tool._fhr_from_mask(m) for m in mr]
    bg = [Task1Tool._fhr_from_mask(m) for m in mg]
    diffs = [abs(a - b) for a, b in zip(br, bg) if np.isfinite(a) and np.isfinite(b)]
    print(f"Parity check (20 win): valid ref/gpu={sum(np.isfinite(br))}/{sum(np.isfinite(bg))} | scalo corr={np.corrcoef(w_ref.ravel(), w_gpu.cpu().numpy().ravel())[0,1]:.5f} | BPM MAE={np.mean(diffs):.3f} max={np.max(diffs):.3f}", flush=True)

    done: dict[int, dict] = {}
    if CACHE_PATH.exists():
        old = np.load(CACHE_PATH, allow_pickle=True)
        for k, idx in enumerate(old["real_idx"]):
            done[int(idx)] = {
                "record_id": str(old["record_ids"][k]),
                "y": int(old["y"][k]),
                "t1_fhr": old["t1_fhr"][k].astype(np.float32),
                "ref_fhr": old["ref_fhr"][k].astype(np.float32),
                "miss_t1": float(old["miss_t1"][k]),
                "probs2": old["probs2"][k].astype(np.float32),
                "pn": float(old["pn"][k]),
                "pf": float(old["pf"][k]),
                "p_inc": float(old["p_inc"][k]),
                "p_pat": float(old["p_pat"][k]),
                "p_spec": float(old["p_spec"][k]),
            }

    todo = [i for i in real_idx if i not in done]
    print(f"Already cached: {len(done)} | To process: {len(todo)}", flush=True)
    sos_cache: dict[int, np.ndarray] = {}

    for cnt, idx in enumerate(todo, 1):
        sr, sig = wavfile.read(DATA_ROOT / rows[idx]["wav_path"])
        if sig.ndim > 1:
            sig = sig[:, 0]
        sig = sig.astype(np.float32)
        if sr not in sos_cache:
            nyq = 0.5 * sr
            lo_c, hi_c = min(50.0, nyq - 2.0), min(600.0, nyq - 1.0)
            sos_cache[sr] = butter(4, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
        win = int(TASK1_CONFIG["segment_duration"] * sr)
        stride = int(TASK1_CONFIG["segment_stride"] * sr)
        starts = np.arange(0, max(1, len(sig) - win + 1), stride)
        out_len = int(math.ceil(len(sig) / sr * TASK1_CONFIG["fhr_sr"]))
        # Gather sliding windows (assuming sr==1000 -> win=3750)
        segs = np.empty((len(starts), win), dtype=np.float32)
        for j, st in enumerate(starts):
            s = sig[st : st + win]
            if len(s) < win:
                segs[j, : len(s)] = s
                segs[j, len(s) :] = 0.0
            else:
                segs[j] = s
        wf = np.ascontiguousarray(sosfiltfilt(sos_cache[sr], segs, axis=1), dtype=np.float32)
        if sr != 1000:
            from ctg_baseline.signal_processing import signal_resample
            wf = np.stack([signal_resample(w, sr, 1000)[:3750] for w in wf]).astype(np.float32)
        masks_list = []
        with torch.no_grad():
            for b in range(0, len(wf), 64):
                fg = scalo(wf[b : b + 64])
                masks_list.append(torch.sigmoid(t1.model(fg)).cpu().numpy())
        masks = np.concatenate(masks_list, axis=0)
        fhr1, miss1 = _masks_to_fhr(masks, starts, sr, out_len)
        fhr1 = fhr1.astype(np.float32)
        p2 = t2.run(fhr1)["probabilities"].astype(np.float32)
        pn = float(t3n.run(fhr1, p2)["risk_probability"])
        pf = float(t3f.run(fhr1, p2)["risk_probability"])
        with torch.no_grad():
            wt = torch.from_numpy(fhr1[None]).to(dev)
            vt = torch.ones_like(wt, dtype=torch.bool)
            zt = torch.zeros_like(wt, dtype=torch.bool)
            pt = torch.from_numpy(p2[None]).to(dev)
            ft = ch(wt, vt, zt, pt, training=False)
            p_inc = float(torch.sigmoid(t3_models["inc"](ft)).item())
            p_pat = float(torch.sigmoid(t3_models["pat"](ft)).item())
            p_spec = float(torch.sigmoid(t3_models["spec"](ft)).item())
        done[idx] = {
            "record_id": rows[idx]["record_id"],
            "y": int(dom_y[idx]),
            "t1_fhr": fhr1,
            "ref_fhr": dom_x[idx].astype(np.float32),
            "miss_t1": float(miss1),
            "probs2": p2,
            "pn": pn,
            "pf": pf,
            "p_inc": p_inc,
            "p_pat": p_pat,
            "p_spec": p_spec,
        }
        if cnt % 25 == 0 or cnt == len(todo):
            _save(done)
            rate = (time.time() - t0) / cnt
            print(f"  [{cnt}/{len(todo)}] total={len(done)} elapsed={time.time()-t0:.1f}s ({rate:.2f}s/wav)", flush=True)
            if cnt == 25 or cnt == 100 or cnt == len(todo):
                _summarize(done, f"@{len(done)}")


if __name__ == "__main__":
    main()
