"""Calibration-only sensitivity of the frozen public model to signal preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.special import expit

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task2Tool, Task3Tool, fill_fhr

from .evaluation import fit_blend, metrics, split
from .fusion import risk_logit, segment, standardized
from .train import load_waves


def repair(x):
    """Replace only single-sample spikes with two agreeing flanks."""
    center = x[:, 1:-1]
    estimate = (x[:, :-2] + x[:, 2:]) * 0.5
    spike = (np.abs(center - estimate) > 9) & (np.abs(x[:, :-2] - x[:, 2:]) < 4)
    fixed = x.copy()
    fixed[:, 1:-1] = np.where(spike, estimate, center)
    return fixed


@torch.inference_mode()
def audit(cache, folder):
    with np.load(cache) as c:
        raw = load_waves(cache, str(c["wave_sha256"]))
        _, cal, _ = split(c["groups"])
        y = c["y"][cal]
    device = torch.device("cpu")
    seg = Task2Tool(device).model
    classifier = Task3Tool(device, CHECKPOINTS["task3_native"]).model
    orig = np.load(folder / "public.npy")[cal]
    report = {"original": metrics(y, orig)}
    for name, transform in [
        ("reverse", lambda x: x[:, ::-1].copy()),
        ("repair", repair),
        ("median3", lambda x: median_filter(x, size=(1, 3), mode="nearest")),
    ]:
        output = []
        for batch in np.array_split(cal, (len(cal) + 15) // 16):
            filled = transform(np.stack([fill_fhr(raw[i])[0] for i in batch]))
            p = segment(seg, filled)
            output.append(
                classifier(torch.from_numpy(standardized(filled)[:, None]), p).flatten().numpy()
            )
        result = np.concatenate(output)
        np.save(folder / (name + "_cal.npy"), result)
        score = np.column_stack([risk_logit(orig), risk_logit(result)])
        beta = fit_blend(score, y)
        report[name] = {
            "single": metrics(y, result),
            "stack_calibration": metrics(y, expit(score @ beta[:-1] + beta[-1])),
            "coefficients": beta.tolist(),
        }
        print(name, report[name], flush=True)
    (folder / "probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(4)
    audit(Path("runs/task3/train.npz"), Path("runs/task3/upgrade"))
