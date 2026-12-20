"""Residual single-window prediction with directed transitions between local states."""

from __future__ import annotations

import numpy as np
import torch

from .context8 import OUT, fit
from .deep_gate import Gate
from .deep_maps import cache, signatures
from .deep_readout import describe
from .domain7 import center
from .outside import transform
from .refine import RESULTS, read, weights, write
from .research import Data
from .train import save_checkpoint
from .transitions8 import design, moments, projection


def features(maps, x, params):
    return np.column_stack([describe(maps, x, "joint"), *moments(maps, params)])


def readout(raw, a, mu, sd, width):
    h = transform(raw, mu, sd)
    h[:, width:] *= 0.17
    return design(h, a)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.params = [v.numpy() for v in state["proj"]]
        self.mu, self.sd, self.b = [state[k].numpy() for k in ("mu", "sd", "b")]
        self.width = state["width"]

    def logits(self, maps, x, a):
        raw = features(maps, x, self.params)
        h = readout(raw, a, self.mu, self.sd, self.width)
        return h @ self.b[:-1] + self.b[-1]


class Transition(Gate):
    def __init__(self, state):
        super().__init__(state["prior"])
        self.head = state["transition"]

    def restore(self, folder):
        base = super().restore(folder)
        base["extension"]["deep"]["transition"] = self.head
        base["branches"].append("transition")
        return base

    def logits(self, values, a, variability):
        z = super().logits(values[:, :-1], a, variability)
        # The final three columns must be joint, future and transition.
        return z + 0.5 * (values[:, -1] - values[:, -3])


def train(d, maps, full):
    indices = np.arange(len(d.y)) if full else d.tr
    params = projection(maps, indices)
    raw = np.vstack(
        [features(maps[i], d.x[i], params) for i in np.array_split(indices, 260)]
    )
    width = describe(maps[:1], d.x[:1], "joint").shape[1]
    mu, sd = center(raw)
    h = readout(raw, d.phase[indices], mu, sd, width)
    del raw
    b = fit(h, d.y[indices], 0.025)
    head = {
        "proj": [torch.from_numpy(v) for v in params],
        "encoders": signatures(),
        "width": width,
        "mu": torch.from_numpy(mu),
        "sd": torch.from_numpy(sd),
        "b": torch.from_numpy(b),
    }
    root = RESULTS.parent.parent / "checkpoints" if full else RESULTS
    prior = weights(root / ("task3_gate.pt" if full else "gate_eval.pt"))
    name = "task3_transition.pt" if full else "transition_eval.pt"
    result = save_checkpoint(
        root / name, {"format": 7, "transition": head, "prior": prior}
    )
    print(name, result, flush=True)
    if not full:
        pred = Predictor(head)
        z = np.concatenate(
            [
                pred.logits(maps[j], d.x[j], d.phase[j])
                for j in np.array_split(d.test, 72)
            ]
        )
        np.save(OUT / "transition_eval.npy", z)
    return result


if __name__ == "__main__":
    if read(OUT / "transition.json")["choice"] != "transition_light_0.025":
        raise ValueError("Review the changed calibration result before packaging")
    d = Data()
    maps = cache(d)
    write(
        OUT / "sequence_models.json",
        {"eval": train(d, maps, False), "full": train(d, maps, True)},
    )
