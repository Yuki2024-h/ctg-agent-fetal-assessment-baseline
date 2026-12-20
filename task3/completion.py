"""Predict and integrate conditional FHR trajectories beyond the observed window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from .evaluation import metrics
from .label_process import ordered_pairs
from .outside import observations, transform
from .quiet_data import LEVEL, cutoff
from .research import Data

OUT = Path("runs/task3/chase")


def targets(d, ids):
    """Verified non-overlapping samples, ordered outwards from the visible boundary."""
    pairs = ordered_pairs(d, ids)
    index = np.empty(len(d.y), dtype=int)
    index[ids] = np.arange(len(ids))
    curves = np.empty((len(ids), 120), np.float32)
    valid = np.empty_like(curves, dtype=bool)
    for start in range(0, len(pairs), 128):
        a, b = pairs[start : start + 128].T
        for dest, source, region in (
            (a, b, slice(2400, None)),
            (b, a, slice(2399, None, -1)),
        ):
            raw = d.waves[source, region].reshape(len(dest), 120, 20)
            ok = np.isfinite(raw) & (raw >= 50) & (raw <= 210)
            n = ok.sum(-1)
            x = np.where(ok, raw, 0).sum(-1) / n.clip(1)
            for j, k in enumerate(index[dest]):
                good = n[j] >= 15
                valid[k] = good
                curves[k] = (
                    np.interp(np.arange(120), np.flatnonzero(good), x[j, good])
                    if good.any()
                    else 140.0
                )
    return curves, valid


def boundary(tokens, a):
    """One-minute, coverage-weighted baseline at the observed edge."""
    t = np.asarray(tokens, dtype=np.float16).astype(np.float32)

    def baseline(s):
        w = t[:, 10, s]
        return 140 + 20 * (t[:, 0, s] * w).sum(1) / w.sum(1).clip(1)

    left, right = baseline(slice(0, 12)), baseline(slice(-12, None))
    return np.where(a > 0, left, np.where(a < 0, right, (left + right) * 0.5))


class Completion(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(n, 96, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(96, 48, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.distribution = nn.Linear(97, 240)
        self.wave = nn.Sequential(
            nn.Linear(124, 32), nn.SiLU(), nn.Linear(32, 12), nn.SiLU()
        )
        self.risk = nn.Sequential(
            nn.Linear(109, 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, 1)
        )
        self.register_buffer(
            "basis",
            torch.tensor(dct(np.eye(120), axis=0, norm="ortho"), dtype=torch.float32),
        )
        noise = torch.randn(6, 120, generator=torch.Generator().manual_seed(181))
        self.register_buffer("noise", torch.cat([noise, -noise]))

    def encode(self, x, a):
        raw = self.encoder(x)
        return torch.cat([raw, 0.45 * raw * a[:, None], a[:, None]], 1)

    def generate(self, h, center, scale, noise):
        mu, logscale = self.distribution(h).chunk(2, 1)
        logscale = logscale.clamp(-2, 1.1)
        coefficients = mu[:, None] + noise * logscale[:, None].exp()
        return (
            ((coefficients * scale + center) @ self.basis).clamp(-4.5, 3.5),
            mu,
            logscale,
        )

    def classify(self, h, curves):
        summary = torch.stack(
            [curves.mean(-1), curves.std(-1), curves.amin(-1), curves.amax(-1)], -1
        )
        wave = self.wave(torch.cat([curves, summary], -1))
        return self.risk(
            torch.cat([h[:, None].expand(-1, curves.size(1), -1), wave], -1)
        ).squeeze(-1)


def marginal(logits):
    return torch.logsumexp(F.logsigmoid(logits), 1) - torch.logsumexp(
        F.logsigmoid(-logits), 1
    )


class Predictor:
    def __init__(self, state, device="cpu"):
        self.device = device
        self.center, self.scale = state["center"].numpy(), state["scale"].numpy()
        self.mean, self.std = state["mean"].to(device), state["std"].to(device)
        self.control = state["control"]
        self.nets = []
        for params in state["nets"]:
            model = Completion(len(self.center))
            model.load_state_dict(params)
            self.nets.append(model.to(device).eval())

    @torch.inference_mode()
    def infer(self, features, tokens, alignment):
        a = np.asarray(alignment, dtype=np.float32)
        raw = observations(features, tokens, a)
        x = torch.as_tensor(transform(raw, self.center, self.scale), device=self.device)
        phase = torch.as_tensor(a, device=self.device)
        edge = torch.as_tensor(boundary(tokens, a), device=self.device)[:, None, None]
        scores, paths = [], []
        for net in self.nets:
            h = net.encode(x, phase)
            if self.control:
                curves = torch.zeros(len(a), 1, 120, device=self.device)
            else:
                residual, _, _ = net.generate(h, self.mean, self.std, net.noise)
                generated = (edge + 20 * residual).clamp(50, 210)
                paths.append(generated)
                curves = (generated - 140) / 20
            scores.append(marginal(net.classify(h, curves)))
        draws = torch.cat(paths, 1).cpu().numpy() if paths else None
        return torch.stack(scores).mean(0).cpu().numpy(), draws

    def logits(self, waves, features, tokens, alignment):
        return self.infer(features, tokens, alignment)[0]


def train(x, a, y, edge, truth, coverage, state, seed):
    torch.manual_seed(seed)
    net = Completion(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 13, eta_min=0.00015)
    target = ((truth - edge[:, None]) / 20 @ net.basis.T - state["mean"]) / state["std"]
    rng = np.random.default_rng(seed)
    control = state["control"]
    for _ in range(13):
        for i in np.array_split(rng.permutation(len(x)), (len(x) + 383) // 384):
            h = net.encode(x[i], a[i] * (torch.rand(len(i)) > 0.1))
            noise = torch.randn(len(i), 2, 120)
            paths, mu, ls = net.generate(
                h, state["mean"], state["std"], torch.cat([noise, -noise], 1)
            )
            curves = ((edge[i, None, None] + 20 * paths).clamp(50, 210) - 140) / 20
            z = marginal(
                net.classify(h, torch.zeros_like(curves) if control else curves)
            )
            loss = F.binary_cross_entropy_with_logits(z, y[i])
            true_z = net.classify(h, (truth[i, None] - 140) / 20).flatten()
            if not control:
                nll = (ls + 0.5 * ((target[i] - mu) * torch.exp(-ls)).square()).mean(1)
                paired = F.binary_cross_entropy_with_logits(
                    true_z, y[i], reduction="none"
                )
                loss = loss + (coverage[i] * (0.22 * nll + 0.35 * paired)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    print("trained", seed, control, flush=True)
    return net.eval().state_dict()


def assess(d, state, actual, valid):
    model = Predictor(state)
    parts = [
        model.infer(d.x[i], d.tokens[i], d.phase[i]) for i in np.array_split(d.ca, 28)
    ]
    p = expit(np.concatenate([part[0] for part in parts]))
    q = d.x[d.ca, LEVEL] <= cutoff(d)
    y = d.y[d.ca]
    result = {"all": metrics(y, p), "quiet": metrics(y[q], p[q])}
    if not state["control"]:
        paths = np.concatenate(
            [draws for _, draws in parts if draws is not None], axis=0
        )
        edge = boundary(d.tokens[d.ca], d.phase[d.ca])
        result["waveform"] = {
            "valid_bins": int(valid.sum()),
            "generated_mean_mae_bpm": float(abs(paths.mean(1) - actual)[valid].mean()),
            "edge_persistence_mae_bpm": float(
                abs(edge[:, None] - actual)[valid].mean()
            ),
            "mean_draw_sd_bpm": float(paths.std(1)[valid].mean()),
        }
    return result


def fit(full):
    d = Data()
    ids = np.arange(len(d.y)) if full else d.tr
    truth, valid = targets(d, ids)
    audit = None if full else targets(d, d.ca)
    del d.waves
    rows = np.array_split(ids, (len(ids) + 95) // 96)
    edge = np.concatenate([boundary(d.tokens[i], d.phase[i]) for i in rows])
    raw = np.vstack([observations(d.x[i], d.tokens[i], d.phase[i]) for i in rows])
    lo, center, hi = np.percentile(raw, [10, 50, 90], axis=0).astype(np.float32)
    scale = np.where(hi > lo, 0.5 * (hi - lo), 1.0)
    x = torch.from_numpy(transform(raw, center, scale))
    del raw
    coef = np.asarray(dct((truth - edge[:, None]) / 20, norm="ortho", axis=1))
    coverage = torch.from_numpy(valid.mean(1).astype(np.float32))
    args = (
        x,
        torch.from_numpy(d.phase[ids]),
        torch.from_numpy(d.y[ids]).float(),
        torch.from_numpy(edge),
        torch.from_numpy(truth),
        coverage,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "full" if full else "dev"
    print(prefix, len(ids), x.shape, flush=True)
    for control in (False, True):
        state = {
            "digest": d.digest,
            "control": control,
            "center": torch.from_numpy(center),
            "scale": torch.from_numpy(scale),
            "mean": torch.from_numpy(coef.mean(0)),
            "std": torch.from_numpy(coef.std(0).clip(0.01)),
        }
        state["nets"] = [train(*args, state, seed) for seed in (301, 761)]
        name = "completion_control" if control else "completion"
        torch.save(state, OUT / f"{prefix}_{name}.pt")
        if audit is not None:
            report = assess(d, state, *audit)
            (OUT / f"{name}.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            print(report, flush=True)


@torch.inference_mode()
def diagnose():
    """On calibration only, measure the value of observing the actual hidden trajectory."""
    d = Data()
    state = torch.load(OUT / "dev_completion.pt", weights_only=True, map_location="cpu")
    if state["digest"] != d.digest or state["control"]:
        raise ValueError("Expected the matching development generator")
    actual, _ = targets(d, d.ca)
    del d.waves
    model = Predictor(state)
    parts = []
    for part in np.array_split(np.arange(len(d.ca)), 28):
        i = d.ca[part]
        x, t, a = d.x[i], d.tokens[i], d.phase[i]
        z, paths = model.infer(x, t, a)
        if paths is None:
            raise ValueError("No generator draws")
        features = torch.from_numpy(
            transform(observations(x, t, a), model.center, model.scale)
        )
        signals = torch.from_numpy(np.stack([actual[part], paths.mean(1)], 1))
        scores = torch.stack(
            [
                net.classify(
                    net.encode(features, torch.from_numpy(a)), (signals - 140) / 20
                )
                for net in model.nets
            ]
        ).mean(0)
        parts.append(np.column_stack([z, scores.numpy()]))
    y = d.y[d.ca]
    quiet = d.x[d.ca, LEVEL] <= cutoff(d)
    report: dict[str, object] = {
        "definition": "Calibration only. Same frozen classifier, three views. The true missing curve uses a second window unavailable at deployment and is not a performance bound."
    }
    for name, score in zip(
        ("generated", "true_missing_curve", "generated_mean"),
        np.vstack(parts).T,
        strict=True,
    ):
        report[name] = {
            "all_auroc": metrics(y, expit(score))["auroc"],
            "quiet_auroc": metrics(y[quiet], expit(score[quiet]))["auroc"],
        }
    (OUT / "completion_context.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.diagnose:
        diagnose()
    else:
        fit(args.full)
