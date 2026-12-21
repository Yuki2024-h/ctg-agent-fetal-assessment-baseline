"""V9: Combine a single-window risk and a conditional model of missing evidence."""

from __future__ import annotations

import numpy as np

from .rank_experiment import digest
from .refine import RESULTS, read, weights, write
from .stage9 import OUT
from .tangent8 import Tangent
from .train import save_checkpoint


class Marginal:
    def __init__(self, state):
        self.student = state["student"]
        self.source = state["source"]
        self.full = state["full"]
        if self.student["full"] != self.full or self.student["source"] != self.source:
            raise ValueError("Incompatible student parameters")

    def restore(self, folder):
        path = folder / ("task3_tangent.pt" if self.full else "tangent_eval.pt")
        if digest(path) != self.source:
            raise ValueError("Mismatched tangent checkpoint")
        original = weights(path)
        self.prior = Tangent(original)
        base = self.prior.restore(folder)
        shared = original["tangent"]
        base["extension"]["student"] = {
            **self.student,
            **{k: shared[k] for k in ("mu", "sd", "v")},
        }
        base["branches"].append("marginal")
        return base

    def logits(self, values, a, variability):
        baseline = self.prior.logits(values[:, :-1], a, variability)
        return 0.5 * (baseline + values[:, -1])


def package():
    models = {}
    for full in (False, True):
        tag = "full" if full else "eval"
        path = OUT / f"conditional_{tag}.pt"
        if read(OUT / "conditional_models.json")[tag] != digest(path):
            raise ValueError("Changed student checkpoint")
        student = weights(path)
        root = RESULTS.parent.parent / "checkpoints" if full else RESULTS
        parent = root / ("task3_tangent.pt" if full else "tangent_eval.pt")
        if digest(parent) != student["source"]:
            raise ValueError("Incompatible source")
        source = weights(parent)["tangent"]
        # Reference the existing landmarks instead of duplicating them.
        for k in ("mu", "sd", "v"):
            np.testing.assert_array_equal(student.pop(k).numpy(), source[k].numpy())
        state = {
            "format": 9,
            "full": full,
            "student": student,
            "source": student["source"],
        }
        models[tag] = save_checkpoint(
            root / ("task3_marginal.pt" if full else "marginal_eval.pt"), state
        )
        print(tag, models[tag], flush=True)
    write(OUT / "marginal_models.json", models)


if __name__ == "__main__":
    package()
