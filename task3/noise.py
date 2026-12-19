"""Forward correction for the mismatch between window evidence and shared labels."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .distill import Predictor as IntervalPredictor
from .evaluation import metrics
from .evidence import fit_evidence
from .fit_events import SEEDS
from .research import ROOT, Data


def grouped_scores(x, y, groups):
    """Use group-disjoint, robustly scaled logistic regressions for noise anchors."""
    oof = np.empty(len(y))
    folds = np.array_split(np.random.default_rng(339).permutation(np.unique(groups)), 4)
    for valid in folds:
        mask = np.isin(groups, valid)
        train = x[~mask].astype(float)
        labels = y[~mask]
        lo, mid, hi = np.percentile(train, [10, 50, 90], axis=0)
        scale = np.where(hi > lo, (hi - lo) / 2, 1.0)

        def transform(values, mid=mid, scale=scale):
            return np.column_stack(
                [np.arcsinh((values - mid) / scale).clip(-3, 3), np.ones(len(values))]
            )

        design = transform(train)

        def loss(beta, design=design, labels=labels):
            z = design @ beta
            cost = np.mean(np.logaddexp(z, 0) - labels * z) + 0.01 * (beta @ beta)
            grad = (design.T @ (expit(z) - labels)) / len(z) + 0.02 * beta
            return cost, grad

        fit = minimize(
            loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 250}
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        oof[mask] = expit(transform(x[mask]) @ fit.x)
    return oof


def anchors(y, scores, alignment):
    """Shrink disagreement in each extreme 5% tail, which also includes hard cases."""

    def rate(pos):
        ids = np.flatnonzero(pos)
        if not len(ids):
            raise ValueError("Need examples for each acquisition phase")
        ranked = ids[np.argsort(scores[ids])]
        k = max(1, len(ids) // 20)
        return [float(y[ranked[:k]].mean()), float(1 - y[ranked[-k:]].mean())]

    tail = np.array([rate(alignment < 0), rate(np.ones(len(y), bool)), rate(alignment > 0)])
    return tail, np.minimum(0.5 * tail, 0.12)


def forward_logits(z, alignment, rates):
    """Map the latent probability to the observed-label scale for both fit and inference."""
    a, b = rates[alignment.long() + 1].unbind(1)
    observed = a + (1 - a - b) * z.sigmoid()
    return torch.logit(observed.clamp(1e-6, 1 - 1e-6))


class Predictor(IntervalPredictor):
    def __init__(self, state, device="cpu"):
        super().__init__(state, device)
        self.rates = torch.tensor(state["rates"], dtype=torch.float32, device=device)

    @torch.inference_mode()
    def logits(self, waves, tokens, alignment):
        x = torch.as_tensor(tokens, dtype=torch.float32, device=self.device)
        p = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)
        margins = [forward_logits(net(x, p), p, self.rates) for net in self.models]
        return torch.stack(margins).mean(0).cpu().numpy()


def fit(full):
    d = Data()
    idx = np.arange(len(d.y)) if full else d.tr
    y, g, a = d.y[idx], d.groups[idx], d.phase[idx]
    scores = grouped_scores(d.x[idx], y, g)
    tails, rates = anchors(y, scores, a)
    diag = {
        "group_oof": metrics(y, scores),
        "tail_disagreement": tails.tolist(),
        "transition": rates.tolist(),
    }
    prefix = "full" if full else "dev"
    print(prefix, diag, flush=True)
    (ROOT / f"{prefix}_noise.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    matrix = torch.tensor(rates, dtype=torch.float32)

    def correction(z, alignment):
        return forward_logits(z, alignment, matrix)

    state = {"digest": d.digest, "nets": [], "rates": rates.tolist()}
    tokens = d.tokens[idx]
    for seed in SEEDS:
        print("Fitting noise-aware model", seed, flush=True)
        model = fit_evidence(tokens, y, g, seed, phase=a, transition=correction)
        state["nets"].append(model.state_dict())
        if not full:
            predictor = Predictor(state)
            pred = np.concatenate(
                [
                    predictor.logits(None, d.tokens[ids], d.phase[ids])
                    for ids in np.array_split(d.ca, 24)
                ]
            )
            print(seed, metrics(d.y[d.ca], expit(pred)), flush=True)
    torch.save(state, ROOT / f"{prefix}_noise.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.full)
