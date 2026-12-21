"""Fixed single-record features for the view transfer study. No neighbor lookup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import expit

from .deep_maps import CUTS, Readout, cache, signatures
from .deep_readout import describe
from .evaluation import metrics
from .fusion import risk_logit
from .quiet_data import LEVEL, cutoff
from .research import UPGRADE, Data

OUT = Path("runs/task3/v9")


def ledger(d, idx, z):
    a = d.phase[idx]
    mask = d.x[idx, LEVEL] <= cutoff(d)
    return {
        k: metrics(d.y[idx][m], expit(z[m]))["auroc"]
        for k, m in (
            ("all", np.ones(len(idx), bool)),
            ("early", a < 0),
            ("late", a > 0),
            ("quiet", mask),
        )
    }


def states():
    networks = Readout().risk
    return [
        tuple(param.detach().cpu().numpy() for param in model.classifier.parameters())
        for model in networks
    ]


def marginal(x, params):
    _, b, u, c = params
    return np.maximum(x + b, 0) @ u[0] + c[0]


def probes(maps, heads):
    """Apply the official frozen classifier before and after removing local evidence."""
    output = []
    for (k, l), head in zip(((9, 11), (15, 17)), heads, strict=True):
        w = head[0]
        wave = (
            maps[:, CUTS[k] : CUTS[k + 1]].transpose(0, 2, 1).astype(np.float32)
            @ w[:, :128].T
        )
        pat = (
            maps[:, CUTS[l] : CUTS[l + 1]].transpose(0, 2, 1).astype(np.float32)
            @ w[:, 128:].T
        )
        center = wave + pat
        global_input = center.mean(1)
        value = marginal(global_input, head)
        output.append(value[:, None])
        rw = wave - wave.mean(1, keepdims=True)
        rp = pat - pat.mean(1, keepdims=True)
        for width in (3, 10, 15, 30):

            def reduce(v, span=width):
                return v.reshape(len(v), 60 // span, span, -1).mean(2)

            m = global_input[:, None]
            dw, dp = reduce(rw), reduce(rp)
            sub = m + dw + dp
            alone = marginal(sub, head)
            drop = marginal(m - (dw + dp) * (width / (60 - width)), head)
            wave_only = marginal(m + dw, head)
            pat_only = marginal(m + dp, head)
            gate = ((sub + head[1] > 0) != (m + head[1] > 0)).mean(2)
            for z in (
                alone,
                drop,
                wave_only,
                pat_only,
                alone + value[:, None] - wave_only - pat_only,
                gate,
            ):
                h = z.reshape(len(z), 2, -1)
                output.extend(
                    [h.mean(2), h.std(2), h.max(2), h.min(2)] if width < 30 else [z]
                )
                if width < 30:
                    output.extend([z[:, 0:1], z[:, -1:]])
    return np.column_stack(output).astype(np.float32)


def stage(d):
    OUT.mkdir(exist_ok=True, parents=True)
    maps = cache(d)
    heads = states()
    joint = []
    probe = []
    for k, start in enumerate(range(0, len(d.y), 96)):
        j = slice(start, start + 96)
        m = maps[j]
        joint.append(describe(m, d.x[j], "joint"))
        probe.append(probes(m, heads))
        if k % 64 == 0:
            print("views", start, flush=True)
    x = np.vstack(joint)
    f = np.vstack(probe)
    print(x.shape, f.shape, flush=True)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    print(
        "native mean logit difference",
        abs(f[:, 0] - public).mean(),
        np.corrcoef(f[:, 0], public)[0, 1],
        flush=True,
    )
    for name, z in (
        ("public", public),
        ("native", f[:, 0]),
        ("flow", f[:, f.shape[1] // 2]),
    ):
        print(name, ledger(d, d.ca, z[d.ca]), flush=True)
    np.save(OUT / "joint.npy", x)
    np.save(OUT / "probes.npy", f)
    np.savez(OUT / "features.npz", digest=d.digest, encoders=signatures())


def load_features(d):
    with np.load(OUT / "features.npz") as meta:
        if str(meta["digest"]) != d.digest or list(meta["encoders"]) != signatures():
            raise ValueError(
                "Rebuild frozen views with matching training data and encoders"
            )
    return tuple(
        np.load(OUT / name, mmap_mode="r") for name in ("joint.npy", "probes.npy")
    )


if __name__ == "__main__":
    stage(Data())
