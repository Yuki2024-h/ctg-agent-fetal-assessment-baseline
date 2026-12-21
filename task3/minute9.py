"""Recover the temporal attention control and combine it with a missing-risk student."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .deep_maps import cache, signatures
from .deep_sequence import bases
from .fusion import risk_logit
from .label_process import ordered_pairs
from .latent9 import Scenarios, final_model, minutes, prepare, train_epochs
from .rank_experiment import digest
from .refine import RESULTS, read, weights, write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger
from .train import save_checkpoint


def combine(prior, z, phase):
    alpha = 0.20 - 0.10 * phase
    return prior + alpha * (z - prior)


class Predictor:
    def __init__(self, state):
        if state["encoders"] != signatures():
            raise ValueError("Changed feature extractor")
        self.axes = state["axes"]
        self.nets = []
        for params in state["nets"]:
            net = Scenarios()
            net.load_state_dict(params)
            self.nets.append(net.eval())
        if len(self.nets) != 3:
            raise ValueError("Expected three temporal networks")

    @torch.inference_mode()
    def predict(self, maps, a, public):
        x = torch.from_numpy(minutes(maps, self.axes))
        phase = torch.as_tensor(a, dtype=torch.float32)
        baseline = torch.as_tensor(public, dtype=torch.float32)
        return np.mean(
            [net(x, phase, baseline)[0].numpy() for net in self.nets], axis=0
        )


class Minute:
    def __init__(self, state):
        self.state = state

    def restore(self, folder):
        from .marginal9 import Marginal

        path = folder / (
            "task3_marginal.pt" if self.state["full"] else "marginal_eval.pt"
        )
        if digest(path) != self.state["source"]:
            raise ValueError("Changed marginal checkpoint")
        self.prior = Marginal(weights(path))
        base = self.prior.restore(folder)
        base["extension"]["minute"] = self.state["head"]
        base["branches"].append("minute")
        return base

    def logits(self, values, a, variability):
        base = self.prior.logits(values[:, :-1], a, variability)
        return combine(base, values[:, -1], a)


def train(x, phase, y, public, pair, seed):
    return final_model(train_epochs(x, phase, y, public, pair, seed)).state_dict()


def run(d, full):
    OUT.mkdir(exist_ok=True, parents=True)
    if read(OUT / "latent.json")["choice"]["0.0"] != "0.0_12":
        raise ValueError("Temporal control selection changed")
    tag = "full" if full else "eval"
    idx = np.arange(len(d.y)) if full else d.tr
    pair = ordered_pairs(d, idx)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    phase = torch.as_tensor(d.phase, dtype=torch.float32)
    target = torch.as_tensor(d.y, dtype=torch.float32)
    baseline = torch.as_tensor(public, dtype=torch.float32)
    maps = cache(d)
    del d.tokens
    axes = bases(maps[np.random.default_rng(49).choice(idx, 1250, replace=False)])
    if not full:
        x = prepare(d)
        np.testing.assert_allclose(x[:32], minutes(maps[:32], axes), atol=1e-6)
    else:
        x = np.vstack([minutes(j, axes) for j in np.array_split(maps, 250)])
    x = torch.from_numpy(x)
    nets = []
    for seed in (17, 741, 1287):
        nets.append(train(x, phase, target, baseline, pair, seed))
        print(tag, seed, flush=True)
    head = {"encoders": signatures(), "axes": axes, "nets": nets}
    source = (
        RESULTS.parent.parent / "checkpoints/task3_marginal.pt"
        if full
        else RESULTS / "marginal_eval.pt"
    )
    model = source.with_name("task3_minute.pt" if full else "minute_eval.pt")
    state = {"format": 10, "source": digest(source), "head": head, "full": full}
    summary: dict = {"sha256": save_checkpoint(model, state)}
    if not full:
        pred = Predictor(head)
        scores = {}
        for name, ix in (("cal", d.ca), ("test", d.test)):
            z = np.concatenate(
                [
                    pred.predict(maps[j], d.phase[j], public[j])
                    for j in np.array_split(ix, 80)
                ]
            )
            ref = np.load(OUT / "latent.npz")["0.0_" + name]
            print("attention replay", name, np.max(abs(ref - z)), flush=True)
            prior = np.load(OUT / "prior.npz")[name]
            conditional = np.load(OUT / "conditional_normal.npz")["student_" + name]
            score = combine(0.5 * (prior + conditional), z, d.phase[ix])
            scores[name] = score
            summary[name] = ledger(d, ix, score)
            print(summary[name], flush=True)
        np.savez(
            OUT / "minute.npz",
            cal_indices=d.ca,
            test_indices=d.test,
            digest=d.digest,
            **scores,
        )
    write(OUT / f"minute_{tag}.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(Data(), args.full)
