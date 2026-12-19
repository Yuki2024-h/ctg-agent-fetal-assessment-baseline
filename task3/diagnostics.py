"""Post-hoc bounds for fixed rankings. Never fit or export a threshold."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .evaluation import metrics, split


def limits(y, p):
    """Evaluate whole tied blocks. The two optima need not occur together."""
    metrics(y, p)
    order = np.argsort(-p)
    end = np.r_[np.diff(p[order]) != 0, True]
    tp = np.cumsum(y[order], dtype=float)[end]
    pos = float(y.sum())
    n = len(y)
    total = np.arange(1, n + 1, dtype=float)[end]
    f1 = 2 * tp / (pos + total)
    denominator = np.sqrt(pos * (n - pos) * total * (n - total))
    mcc = (tp * n - pos * total) / np.maximum(denominator, 1)
    return {"max_f1": float(f1.max()), "max_normalized_mcc": float((1 + mcc.max()) / 2)}


def audit(cache, folder):
    with np.load(cache) as c:
        _, _, test = split(c["groups"])
        y = c["y"][test]
    report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    result: dict[str, object] = {
        "description": "Retrospective separate maxima on reused holdout. No deployable threshold."
    }
    for name in ("events", "hybrid"):
        p = np.load(folder / f"{name}_holdout.npy")
        if metrics(y, p) != report["holdout"][name]:
            raise ValueError("Holdout results do not match saved scores")
        result[name] = limits(y, p)
    (folder / "limits.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    audit(Path("runs/task3/train.npz"), Path("runs/task3/upgrade"))
