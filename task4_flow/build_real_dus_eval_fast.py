"""Multiprocessed exact official Task1Tool -> Task2Tool -> Task3Tool on all locally pulled Task 4 .wav files.

Uses exact same DUS_filtering, signal_resample, create_scalogram_from_signal, task1_autofhr.pt,
find_peaks, fill_fhr, Task2Tool, Task3Tool as official/ctg_baseline/tools.py — just parallelizes
the CPU-bound Morlet CWT scalogram computation across workers and keeps GPU fed!
Supports resuming incrementally from cache/real_dus_eval.npz so already-processed records are skipped!
"""

from __future__ import annotations

import csv
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
from common import compute_metrics  # noqa: E402
from ctg_baseline.config import CHECKPOINTS, FHR_MIN, FHR_MAX, TASK1_CONFIG, TASK1_MIN_COVERAGE  # noqa: E402
from ctg_baseline.tools import Task1Tool, Task2Tool, Task3Tool, fill_fhr  # noqa: E402
from models_dl import build_model  # noqa: E402
from train_dl import GpuChannelizer  # noqa: E402

OUT_DIR = Path(r"D:\codabench\task4_flow\cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(r"D:\codabench\official\data")
CACHE_PATH = OUT_DIR / "real_dus_eval.npz"


def _compute_wav_scalograms(wav_path: str) -> tuple[str, np.ndarray, list[int], int, int]:
    sampling_rate, signal = wavfile.read(wav_path)
    if signal.ndim > 1:
        signal = signal[:, 0]
    signal = signal.astype(np.float32)
    window = int(TASK1_CONFIG["segment_duration"] * sampling_rate)
    stride = int(TASK1_CONFIG["segment_stride"] * sampling_rate)
    starts = list(range(0, max(1, len(signal) - window + 1), stride))
    output_length = int(math.ceil(len(signal) / sampling_rate * TASK1_CONFIG["fhr_sr"]))
    feats = np.stack([Task1Tool._scalogram(signal[s : s + window], sampling_rate) for s in starts]).astype(np.float16)
    return wav_path, feats, starts, sampling_rate, output_length


def _masks_to_fhr(masks: np.ndarray, starts: list[int], sampling_rate: int, output_length: int) -> tuple[np.ndarray, float]:
    total = np.zeros(output_length, dtype=np.float64)
    count = np.zeros(output_length, dtype=np.int32)
    win_pts = int(TASK1_CONFIG["segment_duration"] * TASK1_CONFIG["fhr_sr"])
    for start, mask in zip(starts, masks):
        bpm = Task1Tool._fhr_from_mask(mask)
        if not np.isfinite(bpm):
            continue
        first = int(start / sampling_rate * TASK1_CONFIG["fhr_sr"])
        last = min(first + win_pts, output_length)
        total[first:last] += bpm
        count[first:last] += 1
    raw = np.divide(total, count, out=np.full(output_length, np.nan), where=count > 0)
    return fill_fhr(raw)


def main():
    t0 = time.time()
    with (DATA_ROOT / "task4/manifests/train.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    dom = np.load(r"D:\codabench\team\runs\task3\chase\domain.npz")
    dom_x, dom_y = dom["x"], dom["y"].astype(np.int64)

    real_idx = [i for i, r in enumerate(rows) if (DATA_ROOT / r["wav_path"]).is_file() and (DATA_ROOT / r["wav_path"]).stat().st_size > 10000]
    print(f"Found {len(real_idx)} real Task 4 .wav files", flush=True)

    # Load existing cache if present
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

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    if todo:
        paths = [str(DATA_ROOT / rows[i]["wav_path"]) for i in todo]
        # Process in chunks of 12 with 6 CPU workers so RAM stays tiny (<2 GB)
        n_workers = 6
        with mp.Pool(n_workers) as pool:
            for off in range(0, len(todo), 12):
                sub_idx = todo[off : off + 12]
                sub_paths = paths[off : off + 12]
                results = pool.map(_compute_wav_scalograms, sub_paths)
                for idx, (_, feats_fp16, starts, sr, out_len) in zip(sub_idx, results):
                    masks_list = []
                    with torch.no_grad():
                        for b in range(0, len(feats_fp16), 128):
                            fb = torch.from_numpy(feats_fp16[b : b + 128].astype(np.float32)).to(dev)
                            masks_list.append(torch.sigmoid(t1.model(fb)).cpu().numpy())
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
                # Checkpoint save every 24
                if (off + len(sub_idx)) % 24 == 0 or (off + len(sub_idx)) == len(todo):
                    _save(done)
                    print(f"  [{off+len(sub_idx)}/{len(todo)}] total={len(done)} elapsed={time.time()-t0:.1f}s", flush=True)
        _save(done)

    _report(done)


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


def _report(done: dict[int, dict]) -> None:
    keys = sorted(done.keys())
    ys = np.asarray([done[k]["y"] for k in keys], dtype=np.int64)
    miss = np.asarray([done[k]["miss_t1"] for k in keys], dtype=np.float32)
    pn = np.asarray([done[k]["pn"] for k in keys], dtype=np.float32)
    pf = np.asarray([done[k]["pf"] for k in keys], dtype=np.float32)
    pi = np.asarray([done[k]["p_inc"] for k in keys], dtype=np.float32)
    pp = np.asarray([done[k]["p_pat"] for k in keys], dtype=np.float32)
    ps = np.asarray([done[k]["p_spec"] for k in keys], dtype=np.float32)
    probs2 = np.stack([done[k]["probs2"] for k in keys])

    maes, rmses, biases, g10, g20, g40, lin_f, ad1, ad4, ref_ad1, ref_sd, t1_sd, ac1s = [], [], [], [], [], [], [], [], [], [], [], [], []
    err_sds, corrs = [], []
    for k in keys:
        t1f = done[k]["t1_fhr"]
        rf = done[k]["ref_fhr"]
        ok = np.isfinite(rf) & (rf >= 50) & (rf <= 210)
        e = t1f[ok] - rf[ok]
        maes.append(np.mean(np.abs(e)))
        rmses.append(np.sqrt(np.mean(e * e)))
        biases.append(np.mean(e))
        err_sds.append(np.std(e))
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

    print(f"\n=== REAL Task1Tool Physics (N={len(keys)}, pos={int(ys.sum())} [{ys.mean():.3f}]) ===")
    print(f"  abstain(cov<0.95)={(miss > (1-TASK1_MIN_COVERAGE)).mean():.3f} | miss q=[0,.5,.75,.9,.95,1]={np.quantile(miss,[0,.5,.75,.9,.95,1]).round(4)}")
    print(f"  miss y0={miss[ys==0].mean():.4f} y1={miss[ys==1].mean():.4f}")
    print(f"  MAE med/mean/p90={np.median(maes):.2f}/{np.mean(maes):.2f}/{np.quantile(maes,0.9):.2f} | RMSE med/mean/p90={np.median(rmses):.2f}/{np.mean(rmses):.2f}/{np.quantile(rmses,0.9):.2f}")
    print(f"  bias={np.mean(biases):.2f}+/-{np.std(biases):.2f} | err_sd_med={np.median(err_sds):.2f} | corr_med={np.nanmedian(corrs):.4f} | err_ac1={np.nanmean(ac1s):.4f}")
    print(f"  |err|>10/20/40: {np.mean(g10):.4f}/{np.mean(g20):.4f}/{np.mean(g40):.4f} | lin_d2={np.mean(lin_f):.4f} (p90={np.quantile(lin_f,0.9):.4f})")
    print(f"  t1 ad1={np.mean(ad1):.3f} ad4={np.mean(ad4):.3f} | ref ad1={np.mean(ref_ad1):.3f}")
    print(f"  t1 sd={np.mean(t1_sd):.2f} (y0={np.mean(np.array(t1_sd)[ys==0]):.2f}, y1={np.mean(np.array(t1_sd)[ys==1]):.2f}) | ref sd={np.mean(ref_sd):.2f}")
    print(f"  T2 acc/dec: y0=({probs2[ys==0,1].mean():.4f},{probs2[ys==0,2].mean():.4f}) y1=({probs2[ys==1,1].mean():.4f},{probs2[ys==1,2].mean():.4f})")
    print(f"  corr(off_nat, off_flow)={np.corrcoef(pn, pf)[0,1]:.4f}")
    avg3 = (pi + pp + ps) / 3.0
    print("\n=== REAL DUS -> Task1 -> Task2 -> Task3 ===")
    for nm, pr in [("off_native", pn), ("off_flow", pf), ("t3_inc_0s", pi), ("t3_pat_0s", pp), ("t3_spec_0s", ps), ("t3_avg3_0s", avg3)]:
        r = compute_metrics(ys, pr, 0.5)
        print(f"  {nm:12s}: AUC={r['auroc']:.5f} AP={r['ap']:.5f} F1={r['f1']:.5f} nMCC={r['nmcc']:.5f} Brier={r['brier']:.5f}")


if __name__ == "__main__":
    main()
