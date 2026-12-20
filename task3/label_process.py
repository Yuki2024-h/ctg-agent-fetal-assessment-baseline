"""Weak group supervision over three ten-minute slots, evaluated on one window."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .evidence import EvidenceNet
from .quiet_data import LEVEL, cutoff
from .research import Data

OUT = Path("runs/task3/rank")


def ordered_pairs(d, indices):
    """Check one group label and a genuine half-window overlap before joint training."""
    groups = d.groups[indices]
    if np.any(np.unique(groups, return_counts=True)[1] != 2):
        raise ValueError("Expected two windows per training group")
    pairs = indices[np.argsort(groups)].reshape(-1, 2)
    reverse = d.phase[pairs[:, 0]] > 0
    pairs[reverse] = pairs[reverse, ::-1]
    early, late = pairs.T
    if not np.all((d.phase[early] == -1) & (d.phase[late] == 1) & (d.y[early] == d.y[late])):
        raise ValueError("Training pair has incompatible phase or labels")
    for start in range(0, len(pairs), 128):
        a, b = pairs[start : start + 128].T
        if not np.array_equal(d.waves[a, 2400:], d.waves[b, :2400]):
            raise ValueError("Training pair lacks exact overlap")
    return pairs


def join_slots(h):
    """Give the common ten minutes one vote, averaging both contextual embeddings."""
    early, late = h[::2], h[1::2]
    return torch.stack([early[:, 0], (early[:, 1] + late[:, 0]) / 2, late[:, 1]], 1)


def profile(d):
    """Fit-only associations. Task 2 posterior mass is a proxy, not an annotation."""
    pairs = ordered_pairs(d, d.tr)
    y = d.y[pairs[:, 0]]
    report = {
        "groups": len(pairs),
        "positives": int(y.sum()),
        "definition": (
            "Fit groups only. A bit is 1 above the pooled 75th percentile of ten-minute Task 2 "
            "posterior mass on reliable samples. Bits are chronological. The middle slot "
            "averages two views. Associations do not identify the annotation rule."
        ),
    }
    # select_signal channels 9 and 10 follow eleven base channels. Each entry
    # already averages posterior mass over 20 readings at four samples/s.
    for name, channel in (("acceleration", 20), ("deceleration", 21)):
        x = d.tokens[pairs.ravel(), channel].astype(np.float32)
        mass = 5 * x.reshape(-1, 2, 120).sum(-1)
        slots = join_slots(torch.from_numpy(mass)).numpy()
        threshold = float(np.percentile(slots, 75))
        pattern = (slots > threshold) @ np.array([4, 2, 1])
        bins = {}
        for code in range(8):
            labels = y[pattern == code]
            bins[f"{code:03b}"] = {
                "n": len(labels),
                "positive": int(labels.sum()),
                "rate": float(labels.mean()) if len(labels) else None,
            }
        report[name] = {"threshold_seconds": threshold, "patterns": bins}
    return report


class GroupNet(EvidenceNet):
    def __init__(self):
        super().__init__()
        # Each slot combines localized attention, persistent activity, and coverage.
        self.head = nn.Sequential(
            nn.Linear(3 * 129, 64, bias=False),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def slots(self, x):
        h, focus, coverage = self.encode(x)

        def pool(w):
            total = (h * w).unflatten(-1, (2, 30)).sum(-1)
            count = w.unflatten(-1, (2, 30)).sum(-1)
            return total / count.clamp_min(0.001)

        support = coverage.unflatten(-1, (2, 30)).mean(-1)
        return torch.cat([pool(focus), pool(coverage), support], dim=1).transpose(1, 2)

    def single(self, h, phase):
        # Place only the observed slots. Unknown alignment uses both hypotheses.
        blank = torch.zeros_like(h[:, :1])
        left = torch.cat([h, blank], 1)
        right = torch.cat([blank, h], 1)
        known = torch.where(phase[:, None, None] < 0, left, right)
        if torch.any(phase == 0):
            a = self.head(left.flatten(1)).squeeze(1)
            b = self.head(right.flatten(1)).squeeze(1)
            return torch.where(phase < 0, a, torch.where(phase > 0, b, 0.5 * (a + b)))
        return self.head(known.flatten(1)).squeeze(1)


def objective(z, y):
    """Use pairwise logistic ranking alongside the pointwise class loss."""
    loss = F.binary_cross_entropy_with_logits(z, y)
    positive, negative = z[y == 1], z[y == 0]
    if len(positive) and len(negative):
        loss = loss + 0.15 * F.softplus(negative[:, None] - positive).mean()
    return loss


class Predictor:
    def __init__(self, state, device="cpu"):
        self.net = GroupNet()
        self.net.load_state_dict(state["net"])
        self.net.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def logits(self, waves, features, tokens, alignment):
        x = torch.as_tensor(tokens, device=self.device, dtype=torch.float32)
        phase = torch.as_tensor(alignment, device=self.device, dtype=torch.float32)
        return self.net.single(self.net.slots(x), phase).cpu().numpy()


@torch.inference_mode()
def context(d):
    """Calibration only. The merged view cannot be deployed for single-record inference."""
    path = OUT / "dev_label_process.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["control"] or state["digest"] != d.digest:
        raise ValueError("Expected the matched group-supervised development checkpoint")
    net = Predictor(state).net
    pairs = ordered_pairs(d, d.ca)
    scores = []
    for start in range(0, len(pairs), 80):
        ids = pairs[start : start + 80].ravel()
        h = net.slots(torch.from_numpy(d.tokens[ids]).float())
        single = net.single(h, torch.from_numpy(d.phase[ids])).reshape(-1, 2)
        joint = net.head(join_slots(h).flatten(1))
        scores.append(torch.cat([single, joint], 1).numpy())
    first, last, joint = np.vstack(scores).T
    y = d.y[pairs[:, 0]]
    avg = 0.5 * (first + last)
    quiet = d.x[pairs, LEVEL] <= cutoff(d)

    def auc(labels, logits):
        return metrics(labels, expit(logits))["auroc"]

    return {
        "definition": (
            "Calibration only, development model. Early and late use one window per pair. "
            "Mean logit and three slots require both windows and are diagnostic only. "
            "Quiet-window AUROC counts both windows where both qualify. "
            "This is not a holdout score, deployment strategy or performance bound."
        ),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "groups": len(y),
        "positive_groups": int(y.sum()),
        "auroc_per_group": {
            "early": auc(y, first),
            "late": auc(y, last),
            "mean_logit": auc(y, avg),
            "three_slots": auc(y, joint),
        },
        "quiet_windows": int(quiet.sum()),
        "auroc_per_quiet_window": {
            "single": auc(d.y[pairs][quiet], np.column_stack([first, last])[quiet]),
            "mean_logit": auc(d.y[pairs][quiet], np.repeat(avg, 2)[quiet.ravel()]),
            "three_slots": auc(d.y[pairs][quiet], np.repeat(joint, 2)[quiet.ravel()]),
        },
    }


def fit(full, control):
    d = Data()
    pairs = ordered_pairs(d, np.arange(len(d.y)) if full else d.tr)
    del d.waves
    print("Verified groups", len(pairs), "control", control, flush=True)
    torch.manual_seed(482)
    rng = np.random.default_rng(482)
    net = GroupNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    epochs = 11
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    for epoch in range(epochs):
        total = 0.0
        for batch in np.array_split(rng.permutation(len(pairs)), (len(pairs) + 127) // 128):
            ids = pairs[batch].ravel()
            tokens = torch.from_numpy(d.tokens[ids]).float()
            y = torch.from_numpy(d.y[ids]).float()
            phase = torch.from_numpy(d.phase[ids])
            u = torch.rand(len(ids), 1, 1)
            tokens[:, :11] *= u > 0.08
            tokens[:, 11:-1] *= u < 0.92
            h = net.slots(tokens)
            z = net.single(h, phase)
            loss = objective(z, y)
            if not control:
                # Evaluate the same head with all slots visible. Keep the two
                # experiments' single-window dropout and masking streams matched.
                with torch.random.fork_rng(devices=[]):
                    joint = net.head(join_slots(h).flatten(1)).squeeze(1)
                loss = loss + 0.5 * objective(joint, y[::2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(batch)
        sched.step()
        print(epoch + 1, round(total / len(pairs), 6), flush=True)
    state = {"net": net.eval().state_dict(), "digest": d.digest, "control": control}
    OUT.mkdir(parents=True, exist_ok=True)
    label = "full" if full else "dev"
    suffix = "_control" if control else ""
    torch.save(state, OUT / f"{label}_label_process{suffix}.pt")
    if not full:
        predictor = Predictor(state)
        p = expit(
            np.concatenate(
                [
                    predictor.logits(None, None, d.tokens[ix], d.phase[ix])
                    for ix in np.array_split(d.ca, 24)
                ]
            )
        )
        quiet = d.x[d.ca, LEVEL] <= cutoff(d)
        print("Calibration", metrics(d.y[d.ca], p), metrics(d.y[d.ca][quiet], p[quiet]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--control", action="store_true")
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument(
        "--profile", action="store_true", help="Describe fit groups without training"
    )
    diagnostics.add_argument(
        "--context", action="store_true", help="Compare single and paired views on calibration only"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.profile or args.context:
        if args.full or args.control:
            parser.error("Diagnostics cannot be combined with training options")
        OUT.mkdir(parents=True, exist_ok=True)
        diagnostic = profile if args.profile else context
        body = json.dumps(diagnostic(Data()), indent=2, allow_nan=False)
        (OUT / f"label_process_{diagnostic.__name__}.json").write_text(
            body + "\n", encoding="utf-8"
        )
        print(body)
    else:
        fit(args.full, args.control)
