"""Offline inference. No model downloads or cross-record prediction features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .features import extract
from .patch import PatchNet, patches
from .temporal import TemporalNet
from .trees import predict_trees

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "checkpoints" / "task3_chase.pt"
BRANCHES = ("trees", "temporal", "patch")


def risk_probability(log_odds, coverage, prior):
    """A completely unobserved record carries only the training prevalence."""
    return np.where(coverage == 0, prior, expit(log_odds))


def load_net(cls, state, device):
    net = cls()
    net.load_state_dict(state)
    return net.to(device).eval()


class Ensemble:
    """Apply fitted component models to aligned arrays in bounded batches."""

    def __init__(self, models, device="cpu"):
        self.device = device
        self.trees = [{k: v.numpy() for k, v in m.items()} for m in models["trees"]]
        self.temporal = [load_net(TemporalNet, m, device) for m in models["temporal"]]
        self.patch = [load_net(PatchNet, m, device) for m in models["patch"]]

    @torch.inference_mode()
    def logits(self, features, tokens, waves):
        def mean_logits(models, values):
            x = torch.as_tensor(values, device=self.device, dtype=torch.float32)
            return torch.stack([m(x) for m in models]).mean(0).cpu().numpy()

        tree = np.mean([predict_trees(m, features) for m in self.trees], axis=0)
        temporal = mean_logits(self.temporal, tokens)
        patch = mean_logits(self.patch, np.stack([patches(w) for w in waves]))
        return np.column_stack([tree, temporal, patch])


class RiskModel:
    """Native FHR model. Task 4 reconstructed FHR needs separate validation."""

    def __init__(
        self, checkpoint=None, device="cpu", operating_point=None, direct=False
    ):
        if checkpoint is None:
            checkpoint = (
                DEFAULT_MODEL.with_name("task3_rank.pt") if direct else DEFAULT_MODEL
            )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.gate = None
        if state["format"] == 5:
            from .deep_gate import Gate

            self.gate = Gate(state)
            state = self.gate.restore(Path(checkpoint).parent)
        elif state["format"] == 6:
            from .horizon8 import Horizon

            self.gate = Horizon(state)
            state = self.gate.restore(Path(checkpoint).parent)
        elif state["format"] == 7:
            from .sequence8 import Transition

            self.gate = Transition(state)
            state = self.gate.restore(Path(checkpoint).parent)
        elif state["format"] == 8:
            from .tangent8 import Tangent

            self.gate = Tangent(state)
            state = self.gate.restore(Path(checkpoint).parent)
        elif state["format"] == 9:
            from .marginal9 import Marginal

            self.gate = Marginal(state)
            state = self.gate.restore(Path(checkpoint).parent)
        elif state["format"] == 10:
            from .minute9 import Minute

            self.gate = Minute(state)
            state = self.gate.restore(Path(checkpoint).parent)
        if direct:
            from .rank_direct import DIRECT, direct_state
            from .refine import read

            state = direct_state(state, read(DIRECT)["recipe"])
        if operating_point is not None and operating_point not in state.get(
            "operating_points", {}
        ):
            raise ValueError("Unsupported operating point for this checkpoint")
        self.compact = None
        if state["format"] == 4:
            from .deep_ensemble import Compact

            self.compact = Compact(state, device)
            self.names = state["names"]
            self.segmented = False
            self.prior = state["prior"]
            self.shift = state["operating_points"][operating_point or "balanced"]
            return
        self.events = None
        expected = BRANCHES
        if state["format"] in (2, 3):
            from .fusion import EVENT_BRANCHES, WindowEvents

            self.events = WindowEvents(state["extension"], device)
            self.correction = state["correction"]
            expected = (*BRANCHES, *EVENT_BRANCHES)
            if self.events.native is not None:
                expected = (*expected, "public_native")
            if state["format"] == 3:
                expected = (
                    *expected,
                    *state["extension"]["experts"],
                    *state["extension"].get("deep", {}),
                )
                if self.events.student is not None:
                    expected = (*expected, "marginal")
                if self.events.minute is not None:
                    expected = (*expected, "minute")
        if state["format"] not in (1, 2, 3) or tuple(state["branches"]) != expected:
            raise ValueError("Unsupported Task 3 checkpoint")
        self.ensemble = Ensemble(state["models"], device)
        self.names = state["names"]
        self.segmented = state["segmented"]
        self.blend = np.array(state["blend"])
        self.phase_blend = state.get("phase_blend")
        if self.phase_blend is not None and (
            self.events is None or len(self.phase_blend) != len(expected) + 1
        ):
            raise ValueError("Incompatible phase-specific coefficients")
        self.shift = state["shift"]
        self.local = state.get("local")
        if self.local is not None:
            self.cutoff = state["cutoff"]
        if operating_point is not None:
            self.shift = state["operating_points"][operating_point]
        self.prior = state["prior"]

    def predict(self, waves, probabilities=None):
        if self.segmented != (probabilities is not None):
            raise ValueError(
                "Task 2 input must match checkpoint training configuration"
            )
        if probabilities is None:
            probabilities = [None] * len(waves)
        if not len(waves) or len(waves) != len(probabilities):
            raise ValueError("Expected a non-empty, aligned batch")
        features, tokens = [], []
        for wave, prob in zip(waves, probabilities):
            f, t = extract(wave, prob)
            if list(f) != self.names:
                raise ValueError("Checkpoint and feature schema differ")
            features.append(list(f.values()))
            tokens.append(t)
        x = np.asarray(features, dtype=np.float32)
        if self.compact is not None:
            log_odds = self.compact.logits(waves, x)
            return self._output(log_odds, x)
        sequence = np.stack(tokens)
        logits = self.ensemble.logits(x, sequence, waves)
        if self.events is not None:
            from .fusion import adjusted_margin

            extra, alignment = self.events.predict(waves, x, sequence, self.names)
            logits = np.column_stack([logits, extra])
            if self.gate is not None:
                return self._output(
                    self.gate.logits(
                        logits, alignment, x[:, self.names.index("level_std")]
                    ),
                    x,
                )
            log_odds = adjusted_margin(
                logits @ self.blend[:-1] + self.blend[-1], alignment, self.correction
            )
            if self.phase_blend is not None:
                beta = np.asarray(self.phase_blend)
                log_odds += alignment * (logits @ beta[:-1] + beta[-1])
            if self.local is not None:
                weights = np.asarray(self.local["blend"])
                local = adjusted_margin(
                    logits @ weights[:-1] + weights[-1],
                    alignment,
                    self.local["correction"],
                )
                quiet = x[:, self.names.index("level_std")] <= self.cutoff
                log_odds = np.where(quiet, 0.5 * (log_odds + local), log_odds)
        else:
            log_odds = logits @ self.blend[:-1] + self.blend[-1]
        return self._output(log_odds, x)

    def _output(self, log_odds, x):
        log_odds += self.shift
        p = risk_probability(log_odds, x[:, self.names.index("coverage")], self.prior)
        if not np.isfinite(p).all():
            raise ValueError("Non-finite risk encountered")
        return [{"risk_probability": float(v), "risk_class": int(v >= 0.5)} for v in p]

    def run(self, fhr_values, task2_probabilities=None):
        prob = None if task2_probabilities is None else [task2_probabilities]
        return self.predict([fhr_values], prob)[0]
