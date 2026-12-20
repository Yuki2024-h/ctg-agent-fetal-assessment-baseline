"""Share one set of frozen maps across all V7 heads for a given batch."""

from __future__ import annotations

import numpy as np

from . import deep_readout, deep_sequence, domain7, kernel7, uncertain7
from .coupling import pooled_score
from .cross_rank import signatures as base_signatures
from .deep_maps import CUTS, Readout, signatures

LAYERS = tuple(deep_readout.ROUTES) + ("sequence",)
AUX = ("domain7", "domain7_control", "uncertain7", "uncertain7_control", "kernel7")
NEW = LAYERS + AUX
LAYER_INPUTS = (*LAYERS, "future", "teacher", "visible", "transition", "tangent")


def legacy(maps):
    # The auxiliary heads only use the bottleneck and native waveform channels.
    # The first 28 legacy tokens are never used by these heads.
    return np.concatenate(
        [
            np.zeros((len(maps), 28, 60), dtype=maps.dtype),
            maps[:, CUTS[3] : CUTS[4]],
            maps[:, CUTS[9] : CUTS[10]],
        ],
        axis=1,
    )


class Heads:
    def __init__(self, states, device="cpu"):
        self.models = {}
        self.pool = states.get("pool")
        providers = {
            "sequence": deep_sequence.Predictor,
            "domain7": domain7.Predictor,
            "uncertain7": uncertain7.Predictor,
            "kernel7": kernel7.Predictor,
        }
        full = signatures() if any(k in LAYER_INPUTS for k in states) else None
        reduced = base_signatures()
        self.names = list(states)
        for name, state in states.items():
            if state["encoders"] != (full if name in LAYER_INPUTS else reduced):
                raise ValueError("Mismatched public model")
            if name == "pool":
                continue
            kind = "joint" if name in ("future", "teacher", "visible") else name
            if name == "transition":
                from .sequence8 import Predictor

                self.models[name] = Predictor(state)
            elif name == "tangent":
                from .tangent8 import Predictor as TangentPredictor

                self.models[name] = TangentPredictor(state)
            elif kind in deep_readout.ROUTES:
                if state["kind"] != kind:
                    raise ValueError("Layer readout mismatch")
                self.models[name] = deep_readout.Predictor(state, device)
            else:
                self.models[name] = providers[name.removesuffix("_control")](
                    state, device
                )

    def scores(self, maps, features, alignment):
        reduced = (
            legacy(maps) if any(k not in LAYER_INPUTS for k in self.names) else None
        )
        result = {}
        for name in self.names:
            if name == "pool":
                result[name] = pooled_score(reduced, features, alignment, self.pool)
            else:
                data = maps if name in LAYER_INPUTS else reduced
                result[name] = self.models[name].logits(data, features, alignment)
        return result


class Inference:
    def __init__(self, states, device="cpu"):
        self.extractor = Readout(
            device, include_flow=any(k in LAYER_INPUTS for k in states)
        )
        self.heads = Heads(states, device)

    def predict(self, maps, features, alignment):
        return np.column_stack(
            list(self.heads.scores(maps, features, alignment).values())
        )


class Compact:
    """Direct readout without the previous generations of learner checkpoints."""

    def __init__(self, state, device):
        if state["head"]["kind"] != "joint":
            raise ValueError("Unsupported compact readout")
        self.model = Inference({"joint": state["head"]}, device)
        self.event_names = state["events"]

    def logits(self, waves, base):
        from .cadence import phase
        from .selection import select_signal

        maps, p, _ = self.model.extractor.forward(waves)
        event = []
        for wave, prob in zip(waves, p.cpu().numpy(), strict=True):
            f, _ = select_signal(wave, prob)
            if list(f) != self.event_names:
                raise ValueError("Unexpected event feature schema")
            event.append(list(f.values()))
        features = np.column_stack([base, np.asarray(event, dtype=np.float32)])
        return self.model.predict(maps, features, phase(waves)).ravel()
