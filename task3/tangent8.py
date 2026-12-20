"""Single-window neural tangent kernel with synthetic landmarks from aggregate covariance."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit

from .context8 import OUT, auc, fit
from .deep_context import build
from .deep_gate import Gate
from .deep_maps import cache, signatures
from .deep_readout import describe
from .domain7 import center
from .fusion import risk_logit
from .kernel8 import kernel
from .outside import transform
from .quiet_data import LEVEL
from .refine import RESULTS, weights, write
from .research import UPGRADE, Data
from .train import save_checkpoint


def landmarks(x, size):
    # Gaussian combinations of all fit examples, not individual support vectors.
    rng = np.random.default_rng(7641)
    mu = x.mean(0)
    coefficients = rng.standard_normal((size, len(x)), dtype=np.float32)
    return (
        (mu + (coefficients @ (x - mu)) / np.float32(np.sqrt(len(x))))
        .astype(np.float16)
        .astype(np.float32)
    )


def train(x, labels, a, public, size):
    v = landmarks(x, size)
    cov = kernel(v, v, "ntk")
    eig, vec = np.linalg.eigh(cov.astype(float))
    whitening = (vec / np.sqrt(eig.clip(0.003))).astype(np.float32)
    z = np.vstack([kernel(m, v, "ntk") @ whitening for m in np.array_split(x, 32)])
    h = np.column_stack(
        [z, 0.35 * a[:, None] * z, 0.23 * public, 0.23 * a * public, 0.18 * a]
    ).astype(np.float32)
    b = fit(h, labels, 0.000015)
    # Absorb the whitening transform and the temporal interaction into the weights.
    base = whitening @ b[:size]
    interaction = 0.35 * (whitening @ b[size : 2 * size])
    return {
        "v": torch.from_numpy(v.astype(np.float16)),
        "base": torch.from_numpy(base),
        "interaction": torch.from_numpy(interaction),
        "tail": b[-4:].tolist(),
    }


class Predictor:
    def __init__(self, state):
        self.v = state["v"].numpy().astype(np.float32)
        self.base = state["base"].numpy()
        self.interaction = state["interaction"].numpy()
        self.mu = state["mu"].numpy()
        self.sd = state["sd"].numpy()
        self.tail = state["tail"]

    def logits(self, maps, x, a):
        h = transform(describe(maps, x, "joint"), self.mu, self.sd)
        k = kernel(h, self.v, "ntk")
        return (
            k @ self.base
            + a * (k @ self.interaction)
            + 0.18 * a * self.tail[2]
            + self.tail[3]
        )


class Tangent(Gate):
    def __init__(self, state):
        super().__init__(state["prior"])
        self.head = state["tangent"]

    def restore(self, folder):
        base = super().restore(folder)
        base["extension"]["deep"]["tangent"] = self.head
        base["branches"].append("tangent")
        return base

    def logits(self, values, a, variability):
        prior = super().logits(values[:, :-1], a, variability)
        b = self.head["tail"]
        z = values[:, -1] + values[:, self.native] * 0.23 * (b[0] + b[1] * a)
        return 0.7 * prior + 0.3 * z


def run(d):
    OUT.mkdir(parents=True, exist_ok=True)
    maps = cache(d)
    raw = build(d, maps, np.arange(len(d.y)))
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    report: dict = {"models": {}, "calibration": {}}
    for full in (False, True):
        tag = "full" if full else "eval"
        ix = np.arange(len(d.y)) if full else d.tr
        root = RESULTS.parent.parent / "checkpoints" if full else RESULTS
        prior = weights(root / ("task3_gate.pt" if full else "gate_eval.pt"))
        mu, sd = center(raw[ix])
        h = transform(raw[ix], mu, sd)
        sizes = [report["choice"]] if full else [384, 768, 1280]
        heads = {}
        for size in sizes:
            params = train(h, d.y[ix], d.phase[ix], public[ix], size)
            heads[size] = {
                **params,
                "mu": torch.from_numpy(mu),
                "sd": torch.from_numpy(sd),
                "encoders": signatures(),
            }
            if not full:
                predictor = Predictor(heads[size])
                a = d.phase[d.ca]
                z = np.concatenate(
                    [
                        predictor.logits(maps[j], d.x[j], d.phase[j])
                        for j in np.array_split(d.ca, 40)
                    ]
                )
                b = predictor.tail
                z += public[d.ca] * 0.23 * (b[0] + a * b[1])
                report["calibration"][size] = auc(d.y[d.ca], z)
                print(size, report["calibration"][size], flush=True)
        if not full:
            report["choice"] = max(sizes, key=lambda n: report["calibration"][n])
        head = heads[report["choice"]]
        state = {"format": 8, "prior": prior, "tangent": head}
        path = root / ("task3_tangent.pt" if full else "tangent_eval.pt")
        report["models"][tag] = save_checkpoint(path, state)
        print(tag, report["models"][tag], flush=True)
        if not full:
            predictor = Predictor(head)
            x = np.load(OUT / "single_test.npz")["x"][:, :27]
            z = np.concatenate(
                [
                    predictor.logits(maps[j], d.x[j], d.phase[j])
                    for j in np.array_split(d.test, 80)
                ]
            )
            score = Tangent(state).logits(
                np.column_stack([x, z]), d.phase[d.test], d.x[d.test, LEVEL]
            )
            report["auroc"] = auc(d.y[d.test], score)
            print("tangent", report["auroc"], flush=True)
            np.save(OUT / "tangent_eval.npy", expit(score + 0.2))
        write(OUT / "tangent.json", report)


if __name__ == "__main__":
    run(Data())
