"""Write the Task 3 portion of the official baseline output layout."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .data import read_probabilities, read_rows, read_wave
from .ensemble import DEFAULT_MODEL, RiskModel


def predict_manifest(
    manifest,
    input_root,
    output_root,
    model=DEFAULT_MODEL,
    device="cpu",
    batch_size=16,
    seg_root=None,
    operating_point=None,
    direct=False,
):
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    rows = read_rows(manifest, input_root)
    predictor = RiskModel(model, device, operating_point, direct=direct)
    if predictor.segmented != (seg_root is not None):
        raise ValueError("Provide --seg-root only for a model trained with Task 2 inputs")
    target = Path(output_root) / "task3" / "classification.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete predictions. A bad record must not truncate a prior run.
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        with temp.open("w", encoding="utf-8") as handle:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                waves = [read_wave(row["path"]) for row in batch]
                probs = (
                    [read_probabilities(seg_root, row["record_id"]) for row in batch]
                    if seg_root is not None
                    else None
                )
                results = predictor.predict(waves, probs)
                for row, result in zip(batch, results, strict=True):
                    obj = {"record_id": row["record_id"], **result}
                    handle.write(json.dumps(obj, allow_nan=False, ensure_ascii=False) + "\n")
        os.replace(temp, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seg-root", type=Path)
    parser.add_argument("--operating-point", choices=("neutral", "balanced", "recall"))
    parser.add_argument("--direct", action="store_true", help="Use V5 single-view coefficients")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(
        predict_manifest(
            args.manifest or args.input_root / "task3/manifests/train.csv",
            args.input_root,
            args.output_root,
            args.model,
            args.device,
            args.batch_size,
            args.seg_root,
            args.operating_point,
            args.direct,
        )
    )


if __name__ == "__main__":
    main()
