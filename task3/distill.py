"""Training-only privileged teacher from verified pairs of overlapping FHR windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .evaluation import metrics
from .evidence import IntervalNet, fit_evidence
from .fit_events import SEEDS
from .research import ROOT, Data
from .trees import fit_trees, predict_trees


def paired_targets(features, y, groups, alignment, waves, indices):
    """Predict each training pair with a teacher that never fitted its group."""
    _, sizes = np.unique(groups, return_counts=True)
    if not np.all(sizes == 2):
        raise ValueError("Distillation requires pairs in the fit partition")
    a, b = np.argsort(groups).reshape(-1, 2).T
    if not np.all((alignment[a] * alignment[b] == -1) & (y[a] == y[b])):
        raise ValueError("Expected same-label windows with complementary phases")
    left = np.where(alignment[a] < 0, a, b)
    right = np.where(alignment[a] < 0, b, a)
    for start in range(0, len(left), 128):
        sl = slice(start, start + 128)
        if not np.array_equal(waves[indices[left[sl]], 2400:], waves[indices[right[sl]], :2400]):
            raise ValueError("Mismatched overlap in teacher pair")
    # Temporal change and average across windows complement the two individual views.
    u, v = features[left], features[right]
    pair = np.column_stack([u, v, (u + v) * 0.5, v - u])
    labels = y[left]
    oof = np.empty(len(left))
    for fold, valid in enumerate(
        np.array_split(np.random.default_rng(823).permutation(len(left)), 4)
    ):
        keep = np.ones(len(left), dtype=bool)
        keep[valid] = False
        model = fit_trees(pair[keep], labels[keep], seed=100 + fold, rounds=270)
        oof[valid] = expit(predict_trees(model, pair[valid]))
        print("Teacher fold", fold + 1, len(valid), flush=True)
    targets = np.empty(len(y), np.float32)
    targets[left] = targets[right] = 0.65 * labels + 0.35 * oof
    return targets, metrics(labels, oof)


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.models = []
        for weights in state["nets"]:
            net = IntervalNet()
            net.load_state_dict(weights)
            self.models.append(net.to(device).eval())

    @torch.inference_mode()
    def logits(self, waves, tokens, alignment):
        x = torch.as_tensor(np.asarray(tokens, dtype=np.float32), device=self.device)
        a = torch.as_tensor(np.asarray(alignment, dtype=np.float32), device=self.device)
        return torch.stack([net(x, a) for net in self.models]).mean(0).cpu().numpy()


def calibration(state, d):
    predictor = Predictor(state)
    scores = np.concatenate(
        [predictor.logits(None, d.tokens[ids], d.phase[ids]) for ids in np.array_split(d.ca, 24)]
    )
    return metrics(d.y[d.ca], expit(scores))


def fit(full):
    d = Data()
    idx = np.arange(len(d.y)) if full else d.tr
    label = "full" if full else "dev"
    targets, scores = paired_targets(d.x[idx], d.y[idx], d.groups[idx], d.phase[idx], d.waves, idx)
    del d.waves, d.x
    print("Fit-only paired teacher OOF", scores, flush=True)
    if not full:
        base = torch.load(
            Path(__file__).resolve().parent / "results" / "events_eval.pt",
            map_location="cpu",
            weights_only=True,
        )
        control = {"nets": base["extension"]["intervals"]}
        print("Hard-label control", calibration(control, d), flush=True)
    tokens = d.tokens[idx]
    state = {"digest": d.digest, "nets": [], "teacher_oof": scores}
    for seed in SEEDS:
        model = fit_evidence(tokens, targets, d.groups[idx], seed, phase=d.phase[idx])
        state["nets"].append(model.state_dict())
        if not full:
            print("Student ensemble through seed", seed, calibration(state, d), flush=True)
    torch.save(state, ROOT / f"{label}_distill.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.full)
