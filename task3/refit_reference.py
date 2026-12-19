"""Local refit of the official fused architecture under the Task 3 overlap split."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.models import build_task3_fused_model
from ctg_baseline.tools import fill_fhr

from .evaluation import metrics, split
from .fusion import standardized
from .train import load_waves


def fit(waves, seg, y, groups, *, epochs=5, batch_size=32, seed=41, device="cpu"):
    """Train from scratch, choose by calibration BCE and score holdout once."""
    if epochs < 1 or batch_size < 1 or seg.shape != (len(y), 3, 4800):
        raise ValueError("Expected positive training settings and aligned segmentation")
    start = perf_counter()
    train, calibration, holdout = split(groups)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = build_task3_fused_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    targets = torch.as_tensor(y, dtype=torch.float32)
    # Reuse normalized values across epochs. Segmentation stays disk-backed.
    x = np.empty((len(y), 1, 4800), dtype=np.float32)
    for i in range(0, len(y), batch_size):
        chunk = np.stack([fill_fhr(w)[0] for w in waves[i : i + batch_size]])
        x[i : i + batch_size, 0] = standardized(chunk)

    def forward(idx):
        return model(
            torch.from_numpy(x[idx]).to(device), torch.from_numpy(seg[idx]).to(device)
        ).flatten()

    @torch.inference_mode()
    def predict(ids):
        model.eval()
        return torch.cat(
            [forward(ids[i : i + batch_size]).cpu() for i in range(0, len(ids), batch_size)]
        )

    history = []
    best = None
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = binary_cross_entropy(forward(idx), targets[idx].to(device))
            loss.backward()
            optimizer.step()
        schedule.step()
        score = float(binary_cross_entropy(predict(calibration), targets[calibration]))
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            best = deepcopy(model.state_dict())
        history.append(score)
        print(
            f"Epoch {epoch}, calibration BCE {score:.6f}, elapsed {perf_counter() - start:.1f}s",
            flush=True,
        )
    if best is None:
        raise RuntimeError("No finite calibration loss")
    model.load_state_dict(best)
    predictions = predict(holdout).numpy()
    return {
        "description": "Local refit of official Task3PatternFusedCNN with frozen released Task 2. "
        "Fresh classifier initialization and local optimizer settings. Not an official score.",
        "settings": {
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "split_seed": 18457,
            "device": str(device),
            "threads": torch.get_num_threads(),
            "torch": str(torch.__version__),
            "optimizer": "AdamW",
            "lr": 0.002,
            "weight_decay": 0.01,
            "scheduler": "cosine",
            "min_lr": 0.0002,
            "threshold": 0.5,
        },
        "sizes": {"train": len(train), "calibration": len(calibration), "holdout": len(holdout)},
        "calibration_bce": history,
        "best_epoch": best_epoch,
        "holdout": metrics(y[holdout], predictions),
        "fit_and_evaluation_seconds": round(perf_counter() - start, 3),
    }, predictions


def refit(cache, output, **kwargs):
    reference = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    with np.load(cache, allow_pickle=False) as data:
        y, groups = data["y"], data["groups"]
        digest = str(data["wave_sha256"])
    seg = np.load(output / "seg.npy", mmap_mode="r", allow_pickle=False)
    if (
        digest != reference["wave_sha256"]
        or hashlib.sha256(CHECKPOINTS["task2"].read_bytes()).hexdigest()
        != reference["task2_sha256"]
        or hashlib.sha256(seg.data).hexdigest() != reference["seg_sha256"]
    ):
        raise ValueError("Cache mismatch. Re-run task3.reference before refit")
    report, predictions = fit(load_waves(cache, digest), seg, y, groups, **kwargs)
    report["task2_sha256"] = reference["task2_sha256"]
    np.save(output / "refit_holdout.npy", predictions)
    (output / "refit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["holdout"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/task3/train.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/task3/upgrade"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    refit(
        args.cache, args.output, device=args.device, batch_size=args.batch_size, epochs=args.epochs
    )
