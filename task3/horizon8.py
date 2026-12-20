"""Distillation and ranking for one 20-minute record per prediction."""

from __future__ import annotations

import numpy as np

from .context8 import OUT
from .deep_gate import Gate
from .rank_experiment import digest
from .refine import RESULTS, read, weights, write
from .stack8 import EXTRA, encode, extras
from .train import save_checkpoint


class Horizon:
    def __init__(self, state):
        self.recipe = state["recipe"]
        self.heads = state["heads"]
        self.full = state["full"]
        self.source = state["source"]
        self.prior = Gate(state["gate"])
        if list(self.heads) != list(EXTRA):
            raise ValueError("Incorrect expert order")

    def restore(self, folder):
        path = folder / ("task3_deep.pt" if self.full else "deep_eval.pt")
        if digest(path) != self.source:
            raise ValueError("Horizon checkpoint dependency mismatch")
        base = weights(path)
        if self.prior.recipes[0]["names"] != base["branches"]:
            raise ValueError("Unexpected score order")
        base["extension"]["deep"].update(self.heads)
        base["branches"].extend(EXTRA)
        base["phase_blend"] = None
        return base

    def raw(self, values, a, variability):
        r = self.recipe
        v = np.log((1 + variability) / (1 + r["cutoff"]))
        h = encode(values[:, r["ind"]], a, v, r["phase"], r["nonlinear"])
        return h @ r["beta"]

    def logits(self, values, a, variability):
        raw = self.raw(values, a, variability)
        # Equal-weight shrinkage towards the V7 gate with no fitted mixing parameter.
        prior = self.prior.logits(values[:, : -len(EXTRA) + 2], a, variability)
        return 0.5 * (raw + prior)


def package():
    recipe = read(OUT / "single_frozen.json")["recipe"]
    models = {}
    for full in (False, True):
        root = RESULTS.parent.parent / "checkpoints" if full else RESULTS
        tag = "full" if full else "eval"
        source = read(RESULTS / "deep.json")["models"][tag]
        gate = weights(root / ("task3_gate.pt" if full else "gate_eval.pt"))
        if gate["sources"]["deep"] != source:
            raise ValueError("Inconsistent models")
        state = {
            "format": 6,
            "recipe": recipe,
            "heads": extras(full),
            "full": full,
            "source": source,
            "gate": gate,
        }
        models[tag] = save_checkpoint(
            root / ("task3_horizon.pt" if full else "horizon_eval.pt"), state
        )
        print(tag, models[tag], flush=True)
    write(OUT / "models.json", models)


if __name__ == "__main__":
    package()
