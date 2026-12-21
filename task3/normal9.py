"""Fit the selected conditional Gaussian student and verify its one-record readout."""

from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit

from .conditional9 import BASE, OUT, basis, design
from .context8 import fit
from .deep_maps import cache, signatures
from .deep_readout import describe
from .fusion import risk_logit
from .kernel8 import kernel
from .label_process import ordered_pairs
from .outside import transform
from .rank_experiment import digest
from .refine import RESULTS, read, weights, write
from .research import UPGRADE, Data
from .train import save_checkpoint

SELECTED = "gaussian_3_0.12_adaptive_0.35_1.5e-05"


def quadrature(z, a, impact):
    """Integrate risk under a clipped normal, retaining the direct score if uncertain."""
    control, main, mu, m2 = z.T
    mu = mu.clip(-3.0, 3.0)
    var = (m2 - mu**2).clip(0.1, 6.0)
    nodes, weight = np.polynomial.hermite.hermgauss(19)
    t = (mu[:, None] + np.sqrt(var[:, None]) * np.sqrt(2.0) * nodes).clip(-3.0, 3.0)
    phi = np.stack([t, t * t - 2.0, np.tanh(2 * t)], axis=-1)
    effects = impact[0] + a[:, None] * impact[1]
    addition = np.einsum("ijk,ik->ij", phi, effects)
    probability = expit(main[:, None] + addition) @ (weight / np.sqrt(np.pi))
    marginal = logit(probability.clip(1e-7, 1.0 - 1e-7))
    return control + (marginal - control) / (1.0 + var)


class Predictor:
    def __init__(self, state):
        if state["kind"] != "normal9" or state["encoders"] != signatures():
            raise ValueError("Incompatible conditional readout")
        self.v = state["v"].numpy().astype(np.float32)
        self.mu, self.sd, self.common, self.phase, self.tail, self.impact = (
            state[k].numpy() for k in ("mu", "sd", "common", "phase", "tail", "impact")
        )

    def scores(self, maps, features, a, public_logit):
        a = np.asarray(a).reshape(-1)
        u = np.asarray(public_logit).reshape(-1)
        if len(a) != len(maps) or len(u) != len(a):
            raise ValueError("Expected one alignment and public logit per recording")
        raw = describe(maps, features, "joint")
        k = kernel(transform(raw, self.mu, self.sd), self.v, "ntk")
        h = np.column_stack([0.23 * u, 0.23 * u * a, 0.18 * a, np.ones_like(a)]).astype(
            np.float32
        )
        z = k @ self.common + a[:, None] * (k @ self.phase) + h @ self.tail
        return quadrature(z, a, self.impact)


def fit_heads(x, y, a, missing, proj):
    t = 3.0 * np.tanh(missing / 3.0)
    phi = np.column_stack([t, t * t - 2.0, np.tanh(2.0 * t)]).astype(np.float32)
    b0 = fit(x, y, 0.000015)
    b1 = fit(np.column_stack([x, 0.09 * phi, 0.09 * phi * a[:, None]]), y, 0.000015)
    h = np.column_stack([x, np.ones_like(a)])
    gram = (h.T @ h).astype(float)
    moments = cho_solve(
        cho_factor(gram + 0.12 * np.eye(len(gram))), h.T @ np.column_stack([t, t * t])
    )
    b = np.column_stack([b0, np.r_[b1[: x.shape[1]], b1[-1]], moments])
    common, interaction = np.split(b[:-4], 2)
    return {
        "common": torch.from_numpy(proj @ common),
        "phase": torch.from_numpy(0.35 * (proj @ interaction)),
        "tail": torch.from_numpy(b[-4:].copy()),
        "impact": torch.from_numpy(0.09 * b1[-7:-1].reshape(2, 3)),
    }


def run(d):
    OUT.mkdir(exist_ok=True, parents=True)
    if read(OUT / "conditional_normal.json")["choice"]["student"] != SELECTED:
        raise ValueError("Reassess the changed calibration choice before packaging")
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    report = {}
    del d.tokens
    dev = basis(d)
    maps = cache(d)
    for full in (False, True):
        tag = "full" if full else "eval"
        source = (
            RESULTS.parent.parent / "checkpoints/task3_tangent.pt" if full else BASE
        )
        prior = weights(source)["tangent"]
        v = prior["v"].numpy().astype(np.float32)
        eig, vec = np.linalg.eigh(kernel(v, v, "ntk").astype(float))
        proj = (vec / np.sqrt(eig.clip(0.003))).astype(np.float32)
        if full:
            z = np.empty((len(d.y), len(v)), np.float32)
            mu, sd = (prior[k].numpy() for k in ("mu", "sd"))
            for j in np.array_split(np.arange(len(d.y)), 330):
                raw = describe(maps[j], d.x[j], "joint")
                z[j] = kernel(transform(raw, mu, sd), v, "ntk") @ proj
        else:
            z = dev
        pairs = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr)
        ix = pairs.ravel()
        a = d.phase[ix]
        x = design(z[ix], a, public[ix], 0.35)
        state: dict = fit_heads(x, d.y[ix], a, public[pairs[:, ::-1]].ravel(), proj)
        del x, z
        state.update({k: prior[k] for k in ("v", "mu", "sd", "encoders")})
        state.update(kind="normal9", full=full, source=digest(source), digest=d.digest)
        path = OUT / f"conditional_{tag}.pt"
        report[tag] = save_checkpoint(path, state)
        print(tag, report[tag], flush=True)
        model = Predictor(weights(path))

        def predict(j, model=model):
            return model.scores(maps[j], d.x[j], d.phase[j], public[j])

        check = np.array([d.test[0], d.test[3], d.test[7]])
        np.testing.assert_allclose(
            expit(predict(check) + 0.2),
            expit(np.concatenate([predict([j]) for j in check]) + 0.2),
            rtol=0.0,
            atol=1e-5,
        )
        if not full:
            with np.load(OUT / "conditional_normal.npz") as ref:
                for part, idx in (("cal", d.ca), ("test", d.test)):
                    np.testing.assert_array_equal(ref[f"{part}_indices"], idx)
                    pred = np.concatenate([predict(j) for j in np.array_split(idx, 80)])
                    expected = ref[f"student_{part}"]
                    np.testing.assert_allclose(
                        expit(pred + 0.2), expit(expected + 0.2), rtol=0.0, atol=1e-5
                    )
                    report[f"{part}_max_logit_error"] = float(
                        np.max(abs(pred - expected))
                    )
                    report[f"{part}_max_error"] = float(
                        np.max(abs(expit(pred + 0.2) - expit(expected + 0.2)))
                    )
                    report[f"{part}_changed"] = int(
                        np.sum((pred >= -0.2) != (expected >= -0.2))
                    )
                    if report[f"{part}_changed"]:
                        raise ValueError("Replay changed decisions")
                    print(
                        part,
                        report[f"{part}_max_error"],
                        report[f"{part}_changed"],
                        flush=True,
                    )
        write(OUT / "conditional_models.json", report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Data())
