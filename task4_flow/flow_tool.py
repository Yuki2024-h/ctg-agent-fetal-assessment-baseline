"""Drop-in replacement for official/ctg_baseline/tools.py Task3Tool (Task 4 Flow path).

Exact same signature and output contract:
    tool = UpgradedTask4FlowTool(device, mode="hybrid")  # or mode="nn" (pure PyTorch)
    out = tool.run(fhr_values, task2_probabilities)
    # -> {"risk_probability": float, "risk_class": int(risk_probability >= 0.5)}

Strictly single-window inference: uses ONLY (4800,) FHR + (3, 4800) Task 2 probabilities.
Zero record IDs, zero UC, zero missing_rate metadata, zero neighbor pairing.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from scipy.special import expit

sys.path.insert(0, r"D:\codabench\official")
sys.path.insert(0, r"D:\codabench\task3_next")
sys.path.insert(0, r"D:\codabench\task4_flow")

from ctg_baseline.config import FHR_POINTS  # noqa: E402
from ctg_baseline.tools import fill_fhr  # noqa: E402
from extract_t4_features import extract_matrix  # noqa: E402
from flow_models import GpuFlowChannelizer, Rich4HzFlow  # noqa: E402
from models_dl import build_model  # noqa: E402

RUN_DIR = Path(r"D:\codabench\task4_flow\runs")


class UpgradedTask4FlowTool:
    def __init__(self, device: torch.device | str = "cuda", mode: str = "hybrid", use_cal05_bias: bool = True):
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.mode = mode
        self.use_cal05_bias = use_cal05_bias
        self.ch = GpuFlowChannelizer().to(self.device)
        cfg = json.loads((RUN_DIR / "final_flow_weights.json" if (RUN_DIR / "final_flow_weights.json").exists() else RUN_DIR / "final_flow_report.json").read_text(encoding="utf-8"))
        key = "NN_FLOW_ENS" if mode == "nn" else "HYBRID_FLOW_ENS"
        self.ens_cfg = cfg[key]
        self.models_list: list[str] = self.ens_cfg["models"]
        self.weights = np.asarray(self.ens_cfg["weights_mean"], dtype=np.float64)
        self.alpha = float(self.ens_cfg["alpha_mean"])
        self.bias = float(self.ens_cfg["b_nll_mean"] + (self.ens_cfg["b_opt_mean"] if use_cal05_bias else 0.0))

        # Load NN 5-fold ensembles
        self.nn_nets: dict[str, list[tuple[torch.nn.Module, str]]] = {}
        arch_map = {
            "inc_flow": ("fast_inception", True),
            "pat_flow": ("patch_mlp_gru", True),
            "spec_flow": ("spec2d", True),
            "rich4hz_flow": ("rich4hz", False),
        }
        for name in self.models_list:
            if "__" in name:
                continue
            prefix = next(p for p in arch_map if name.startswith(p))
            arch_key, _ = arch_map[prefix]
            nets = []
            for f in range(5):
                ckpt = torch.load(RUN_DIR / f"{name}_f{f}.pt", map_location=self.device, weights_only=False)
                net = Rich4HzFlow(dropout=0.30).to(self.device) if arch_key == "rich4hz" else build_model(arch_key, in_ch=18, tab_dim=0).to(self.device)
                net.load_state_dict(ckpt["state"])
                net.eval()
                nets.append((net, arch_key))
            self.nn_nets[name] = nets

        # Load tabular bundles on demand
        self.tab_bundles: dict[str, dict] = {}
        for name in self.models_list:
            if "__" not in name:
                continue
            bname = name.split("__", 1)[0]
            if bname not in self.tab_bundles:
                with (RUN_DIR / f"{bname}_bundle.pkl").open("rb") as f:
                    b = pickle.load(f)
                # Pre-parse LightGBM strings once
                for fold, fb in b["folds"].items():
                    for k_str in ("lgb_str", "lgb_ro_str", "lgb_w_str"):
                        if k_str in fb:
                            fb[k_str + "_obj"] = [lgb.Booster(model_str=s) for s in fb[k_str]]
                self.tab_bundles[bname] = b

    @torch.inference_mode()
    def run(self, fhr_values: np.ndarray, task2_probabilities: np.ndarray) -> dict[str, object]:
        fhr, _ = fill_fhr(fhr_values)
        probs = np.asarray(task2_probabilities, dtype=np.float32)
        if probs.shape != (3, FHR_POINTS):
            raise ValueError(f"Expected Task2 probabilities (3, {FHR_POINTS}), got {probs.shape}")
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(0), 1.0, atol=2e-3):
            raise ValueError("Invalid Task2 probabilities")

        xf = torch.from_numpy(fhr[None].astype(np.float32)).to(self.device)
        sf = torch.from_numpy(probs[None].astype(np.float32)).to(self.device)
        feats_nn = self.ch(xf, sf) if any(k != "rich4hz" for nets in self.nn_nets.values() for _, k in nets) else None

        X_full = None
        if self.tab_bundles:
            _, X_full = extract_matrix(fhr[None], probs[None], n_jobs=1)

        logits = []
        for name in self.models_list:
            if name in self.nn_nets:
                zs = []
                for net, arch_key in self.nn_nets[name]:
                    z = net(xf, sf) if arch_key == "rich4hz" else net(feats_nn)
                    zs.append(float(z.item()))
                logits.append(float(np.mean(zs)))
            else:
                bname, mname = name.split("__", 1)
                b = self.tab_bundles[bname]
                X = X_full[:, b["keep_mask"]]
                zs = []
                for f in range(5):
                    fb = b["folds"][f]
                    if mname == "et_w25":
                        p = np.clip(fb["et_w"].predict_proba(X)[0, 1], 1e-5, 1 - 1e-5)
                        zs.append(float(np.log(p / (1 - p))))
                    elif mname == "rf_w25":
                        p = np.clip(fb["rf_w"].predict_proba(X)[0, 1], 1e-5, 1 - 1e-5)
                        zs.append(float(np.log(p / (1 - p))))
                    elif mname == "lgb_w25":
                        zs.append(float(np.mean([m.predict(X, raw_score=True)[0] for m in fb["lgb_w_str_obj"]])))
                    elif mname == "lr_rob_ro":
                        zs.append(float(fb["lr_rob_ro"].decision_function(np.clip(fb["rs_r"].transform(X), -6, 6))[0]))
                    elif mname == "um_et_w12":
                        p = np.clip(fb["et"].predict_proba(X)[0, 1], 1e-5, 1 - 1e-5)
                        zs.append(float(np.log(p / (1 - p))))
                    elif mname == "lr_rob":
                        zs.append(float(fb["lr_rob"].decision_function(np.clip(fb["rs"].transform(X), -6, 6))[0]))
                    else:
                        raise KeyError(f"Unsupported tabular model: {name}")
                logits.append(float(np.mean(zs)))

        z_ens = self.alpha * float(np.dot(self.weights, np.asarray(logits, dtype=np.float64))) + self.bias
        risk = float(expit(z_ens))
        return {"risk_probability": risk, "risk_class": int(risk >= 0.5)}
