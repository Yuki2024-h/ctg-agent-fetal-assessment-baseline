"""Within-record gradient signatures of the released native risk classifier."""

from __future__ import annotations

import numpy as np
import torch

from ctg_baseline.config import CHECKPOINTS
from ctg_baseline.tools import Task3Tool, fill_fhr

from .context8 import fit
from .fusion import risk_logit, standardized
from .impulse9 import kernel_features
from .impulse9 import standardized as normalize
from .refine import read, write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features


def signatures(net, x, p):
    """Gradients are per example since all normalization layers are frozen."""
    if net.training:
        raise ValueError("Batch normalization must not share sample statistics")
    x = x.detach().requires_grad_()
    p = p.detach().requires_grad_()
    v = net.wave_block1(x)
    w = net.wave_block2(v)
    h = net.wave_block3(w)
    b = net.pat_block1(p)
    k = net.pat_block2(b)
    u = torch.cat([h.mean(-1), k.mean(-1)], 1)
    z = net.classifier[:4](u).flatten()
    streams = [x, p, v, w, h, b, k]
    grad = torch.autograd.grad(z.sum(), streams)
    parts = []
    for s, g in zip(streams, grad, strict=True):
        t = s.detach()
        scale = float(s.shape[2])
        for out in (g * scale, g * t * scale):
            halves = out.reshape(len(t), -1, 2, t.shape[2] // 2)
            parts.extend([halves.mean(3).flatten(1), halves.std(3).flatten(1)])
    return z.detach().numpy(), torch.cat(parts, dim=1).numpy()


def extract(d):
    target = OUT / "influence.npy"
    ref = read(UPGRADE / "reference.json")
    if ref["wave_sha256"] != d.digest:
        raise ValueError("Changed data")
    net = (
        Task3Tool(torch.device("cpu"), CHECKPOINTS["task3_native"])
        .model.eval()
        .requires_grad_(False)
    )
    seg = np.load(UPGRADE / "seg.npy", mmap_mode="r")
    outputs = []
    logits = []
    for start in range(0, len(d.y), 48):
        ix = slice(start, start + 48)
        x = np.stack([fill_fhr(w)[0] for w in d.waves[ix]])
        z, h = signatures(
            net, torch.from_numpy(standardized(x)[:, None]), torch.tensor(seg[ix])
        )
        outputs.append(h)
        logits.append(z)
        if start % 3072 == 0:
            print("Jacobian", start, flush=True)
    public = np.load(UPGRADE / "public.npy")
    p = torch.sigmoid(torch.from_numpy(np.concatenate(logits))).numpy()
    print("Probability max difference", np.max(abs(public - p)), flush=True)
    np.testing.assert_allclose(p, public, atol=2e-5, rtol=0)
    out = np.vstack(outputs)
    np.save(target, out)
    return out


def run(d):
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    g = extract(d)
    f = normalize(g, d.tr)
    del g
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    y = d.y[d.tr]
    a = d.phase
    ix = np.r_[d.ca, d.test]
    results = {}
    vals = {}
    h = normalize(load_features(d)[0], d.tr)
    for name in ("gradient", "union", "nystrom"):
        if name == "gradient":
            z = f
        elif name == "union":
            z = np.column_stack([h, 0.32 * f])
        else:
            z = kernel_features(np.column_stack([h, 0.55 * f]), d.tr, 1024)
        scale = 0.23 if name == "nystrom" else 7.0
        x = np.column_stack(
            [
                z,
                0.32 * z * a[:, None],
                scale * public,
                scale * public * a,
                0.8 * scale * a,
            ]
        ).astype(np.float32)
        for l2 in (0.000012, 0.000035) if name == "nystrom" else (0.025, 0.1):
            b = fit(x[d.tr], y, l2)
            key = f"{name}_{l2}"
            vals[key] = x[ix] @ b[:-1] + b[-1]
            results[key] = ledger(d, d.ca, vals[key][: len(d.ca)])
            print(key, results[key], flush=True)
        del x, z
    best = max(results, key=lambda k: results[k]["all"])
    write(OUT / "influence.json", {"calibration": results, "choice": best})
    cal, test = np.split(vals[best], [len(d.ca)])
    np.savez(
        OUT / "influence.npz",
        cal=cal,
        test=test,
        cal_indices=d.ca,
        test_indices=d.test,
        digest=d.digest,
    )
    holdout = ledger(d, d.test, test)
    print("influence", holdout, flush=True)
    write(
        OUT / "influence.json",
        {"calibration": results, "choice": best, "holdout": holdout},
    )


if __name__ == "__main__":
    run(Data())
