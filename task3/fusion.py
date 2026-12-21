"""Extra predictors learned from within-record Task 2 evidence and FHR quality."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from scipy.special import logit

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task2Tool, Task3Tool, fill_fhr

from .cadence import phase
from .evidence import EvidenceNet, IntervalNet
from .selection import select_signal
from .trees import predict_trees

EVENT_BRANCHES = ("event_trees", "evidence_net", "interval_net")


def adjusted_margin(margin, alignment, correction):
    slope, offset = correction
    return margin + alignment * (slope * margin + offset)


def segment(net, filled):
    normalized = np.clip((filled - 110.0) / 50.0, -1.2, 2.0)
    return net(torch.from_numpy(normalized[:, None]).to(next(net.parameters()).device))


def standardized(filled):
    return (filled - filled.mean(1, keepdims=True)) / (
        filled.std(1, keepdims=True) + 1e-8
    )


def risk_logit(probability):
    return logit(np.asarray(probability, dtype=float).clip(1e-5, 1 - 1e-5))


class EventPredictors:
    def __init__(self, state, device):
        self.names = state["names"]
        self.device = device
        self.trees = [
            {k: v.numpy() for k, v in tree.items()} for tree in state["trees"]
        ]
        self.nets = []
        for params in state["nets"]:
            model = EvidenceNet()
            model.load_state_dict(params)
            self.nets.append(model.to(device).eval())
        self.intervals = []
        for params in state["intervals"]:
            interval = IntervalNet()
            interval.load_state_dict(params)
            self.intervals.append(interval.to(device).eval())

    @torch.inference_mode()
    def logits(self, features, tokens, alignment):
        t = torch.as_tensor(tokens, dtype=torch.float32, device=self.device)
        tree = np.mean([predict_trees(m, features) for m in self.trees], axis=0)
        neural = torch.stack([net(t) for net in self.nets]).mean(0).cpu().numpy()
        a = torch.as_tensor(alignment, dtype=torch.float32, device=self.device)
        timed = torch.stack([net(t, a) for net in self.intervals]).mean(0).cpu().numpy()
        return np.column_stack([tree, neural, timed])


class ShiftAverage:
    def __init__(self, model, radius):
        self.model = model
        self.radius = radius

    def logits(self, waves, features, tokens, alignment):
        from .scales import average_shifts

        return average_shifts(
            tokens,
            self.radius,
            lambda view: self.model.logits(waves, features, view, alignment),
        )


def context_predictor(name, state, device="cpu"):
    """Build an expert that consumes the current waveform and its two feature views."""
    from . import (
        activation_rank,
        completion,
        cross_rank,
        hard,
        label_process,
        latent,
        mil,
        motif_rank,
        native_rate,
        outside,
        physiology,
        pulse_rank,
        residual_rank,
        scales,
        specialist,
        trigger,
    )

    constructors = {
        "activation_rank": activation_rank.Predictor,
        "activation_all": activation_rank.Predictor,
        "cross_rank": cross_rank.Predictor,
        "pulse_rank": pulse_rank.Predictor,
        "physiology": physiology.Predictor,
        "hard": hard.Predictor,
        "hard_global": hard.Predictor,
        "motif_rank": motif_rank.Predictor,
        "residual_rank": residual_rank.Predictor,
        "completion": completion.Predictor,
        "native_rate": native_rate.Predictor,
        "mil": mil.Predictor,
        "latent": latent.Predictor,
        "simple": specialist.Predictor,
        "specialist": specialist.Predictor,
        "label_process": label_process.Predictor,
        "outside": outside.Predictor,
        "scales": scales.Predictor,
        "trigger": trigger.Predictor,
    }
    family = name.removesuffix("_control")
    model = constructors[family](state, device)
    if family != "scales" and state.get("radius", 0):
        return ShiftAverage(model, state["radius"])
    return model


class Additional:
    """Single-record predictors. Training-only teachers are absent at inference."""

    def __init__(self, states, device):
        from . import distill, noise, trajectory, wave_ssl

        self.models = {}
        self.context = set()
        constructors = {
            "ssl": wave_ssl.Predictor,
            "distill": distill.Predictor,
            "noise": noise.Predictor,
        }
        for name, state in states.items():
            if name == "trajectory":
                self.models[name] = trajectory.Predictor(state)
            elif name in constructors:
                self.models[name] = constructors[name](state, device)
            else:
                self.models[name] = context_predictor(name, state, device)
                self.context.add(name)

    def logits(self, waves, features, tokens, alignment):
        return np.column_stack(
            [
                model.logits(waves, features, tokens, alignment)
                if name in self.context
                else model.logits(
                    features if name == "trajectory" else waves, tokens, alignment
                )
                for name, model in self.models.items()
            ]
        )


class WindowEvents(EventPredictors):
    """Compute every derived channel locally. No input from neighboring records."""

    def __init__(self, state, device):
        super().__init__(state, device)
        if (
            hashlib.sha256(CHECKPOINTS["task2"].read_bytes()).hexdigest()
            != state["task2_sha256"]
        ):
            raise ValueError(
                "Task 2 checkpoint differs from the event-model training source"
            )
        self.deep = None
        if state.get("deep"):
            from .deep_ensemble import Inference

            self.deep = Inference(state["deep"], device)
        self.student = None
        if "student" in state:
            from .normal9 import Predictor

            if self.deep is None or "task3_sha256" not in state:
                raise ValueError("Conditional risk requires the frozen native encoder")
            self.student = Predictor(state["student"])
        self.minute = None
        if "minute" in state:
            from .minute9 import Predictor as TemporalReadout

            if self.student is None:
                raise ValueError("Minute readout requires the marginal model")
            self.minute = TemporalReadout(state["minute"])
        self.segmenter = (
            self.deep.extractor.unet if self.deep else Task2Tool(device).model
        )
        states = state.get("experts", {})
        self.additional = Additional(states, device) if states else None
        self.native = None
        if "task3_sha256" in state:
            native = CHECKPOINTS["task3_native"]
            if hashlib.sha256(native.read_bytes()).hexdigest() != state["task3_sha256"]:
                raise ValueError("Unexpected upstream native checkpoint")
            self.native = (
                self.deep.extractor.risk[0]
                if self.deep
                else Task3Tool(device, native).model
            )

    @torch.inference_mode()
    def predict(self, waves, base, tokens, base_names):
        deep_maps = None
        native_score = None
        filled = None
        if self.deep is not None:
            deep_maps, p, native_score = self.deep.extractor.forward(waves)
        else:
            filled = np.stack([fill_fhr(w)[0] for w in waves])
            p = segment(self.segmenter, filled)
        values, detail = [], []
        for wave, prob in zip(waves, p.cpu().numpy(), strict=True):
            f, t = select_signal(wave, prob)
            if base_names + list(f) != self.names:
                raise ValueError("Unexpected event feature schema")
            values.append(list(f.values()))
            detail.append(t)
        alignment = phase(waves)
        features = np.column_stack([base, np.asarray(values, dtype=np.float32)])
        sequence = np.concatenate([tokens, np.stack(detail)], axis=1)
        logits = self.logits(features, sequence, alignment)
        if self.native is not None:
            if native_score is None:
                raw = torch.from_numpy(standardized(filled)[:, None]).to(self.device)
                native_score = self.native(raw, p).flatten().cpu().numpy()
            logits = np.column_stack([logits, risk_logit(native_score)])
        if self.additional is not None:
            new = self.additional.logits(waves, features, sequence, alignment)
            logits = np.column_stack([logits, new])
        if self.deep is not None:
            logits = np.column_stack(
                [logits, self.deep.predict(deep_maps, features, alignment)]
            )
        if self.student is not None:
            estimate = self.student.scores(
                deep_maps, features, alignment, risk_logit(native_score)
            )
            logits = np.column_stack([logits, estimate])
        if self.minute is not None:
            score = self.minute.predict(deep_maps, alignment, risk_logit(native_score))
            logits = np.column_stack([logits, score])
        return logits, alignment
