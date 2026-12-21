"""Model the missing ten minutes explicitly via a multivariate conditional distribution."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit

from .conditional9 import basis, design
from .context8 import fit
from .fusion import risk_logit
from .label_process import ordered_pairs
from .refine import write
from .research import UPGRADE, Data
from .stage9 import OUT, ledger, load_features


def unseen(d, p, public, probes):
    """Take the non-overlapping half of the complementary fit record."""
    width = probes.shape[1] // 2

    # The 30-bin local response occupies the first two of the last 12 entries per head.
    def endpoints(h):
        early = h[p[:, 1], -11]
        late = h[p[:, 0], -12]
        return np.column_stack([early, late]).ravel()

    peer = public[p[:, ::-1]].ravel()
    wave = endpoints(probes[:, :width])
    flow = endpoints(probes[:, width:])
    u = d.tokens[p[:, ::-1].ravel()].astype(np.float32)
    hidden = np.where(
        np.tile([True, False], len(p))[:, None, None], u[:, :, 120:], u[:, :, :120]
    )
    val = np.column_stack(
        [
            peer,
            wave,
            flow,
            hidden[:, 20].mean(1),
            hidden[:, 21].mean(1),
            hidden[:, 27].mean(1),
            hidden[:, 0].std(1),
        ]
    )
    mu = val.mean(0)
    sd = val.std(0).clip(0.001)
    return (2.5 * np.tanh((val - mu) / (2.5 * sd))).astype(np.float32)


def sigma_points(mu, mom):
    d = mu.shape[1]
    cov = mom - mu[:, :, None] * mu[:, None, :]
    eigen, rot = np.linalg.eigh(0.5 * (cov + cov.transpose(0, 2, 1)))
    spread = rot * np.sqrt(d * eigen.clip(0.04, 4.0))[:, None, :]
    delta = spread.transpose(0, 2, 1)
    return np.concatenate([mu[:, None, :] + delta, mu[:, None, :] - delta], axis=1)


def encode(t):
    return np.concatenate([t, t * t, np.tanh(2 * t)], axis=-1)


def run(d):
    pair = ordered_pairs(d, d.tr)
    idx = pair.ravel()
    val = np.r_[d.ca, d.test]
    keys = np.r_[idx, val]
    pub = risk_logit(np.load(UPGRADE / "public.npy"))
    _, probe = load_features(d)
    t = unseen(d, pair, pub, probe)
    z = basis(d)
    a = d.phase[keys]
    n = len(idx)
    x = design(z[keys], a, pub[keys], 0.35)
    tr = x[:n]
    h = np.column_stack([tr, np.ones_like(a[:n])])
    v = np.column_stack([x[n:], np.ones_like(a[n:])])
    y = d.y[idx]
    b0 = fit(tr, y, 0.000015)
    control = x[n:] @ b0[:-1] + b0[-1]
    responses = np.column_stack([t, (t[:, :, None] * t[:, None, :]).reshape(n, -1)])
    gram = (h.T @ h).astype(float)
    rhs = (h.T @ responses).astype(float)
    preds = {
        r: v @ cho_solve(cho_factor(gram + r * np.eye(len(gram))), rhs)
        for r in (0.10, 0.5, 2.0)
    }
    results = {}
    values = {}
    for cols, name in (
        ([1], "outer"),
        ([1, 2], "outer_both"),
        ([0, 1, 2], "teacher"),
        ([1, 3, 4, 5, 6], "events"),
        (list(range(7)), "full"),
    ):
        latent = encode(t[:, cols])
        aug = np.column_stack([tr, 0.12 * latent, 0.12 * a[:n, None] * latent])
        b = fit(aug, y, 0.000015)
        main = x[n:] @ b[: tr.shape[1]] + b[-1]
        shared, phase = np.split(b[tr.shape[1] : -1], 2)
        effects = 0.12 * (shared[None, :] + phase[None, :] * a[n:, None])
        for penalty, pred in preds.items():
            mu = pred[:, cols].clip(-2.5, 2.5)
            product = pred[:, 7:].reshape(len(val), 7, 7)[:, cols, :][:, :, cols]
            points = sigma_points(mu, product).clip(-2.5, 2.5)
            margins = np.einsum("ijk,ik->ij", encode(points), effects)
            score = logit(expit(main[:, None] + margins).mean(1).clip(1e-7, 1 - 1e-7))
            for mode, w in (
                ("mean", 1.0),
                ("uncertainty", 1 / (1 + margins.var(1))),
                ("early", (a[n:] < 0).astype(float)),
            ):
                out = control + w * (score - control)
                key = f"{name}_{penalty}_{mode}"
                values[key] = out
                results[key] = ledger(d, d.ca, out[: len(d.ca)])
        print(name, max((s["early"], k) for k, s in results.items()), flush=True)
    choices = {k: max(results, key=lambda j: results[j][k]) for k in ("all", "early")}
    report = {"calibration": results, "choice": choices, "holdout": {}}
    write(OUT / "cubature.json", report)
    out = {}
    for k, key in choices.items():
        cal, test = np.split(values[key], [len(d.ca)])
        out[k + "_cal"], out[k + "_test"] = cal, test
        report["holdout"][k] = ledger(d, d.test, test)
    np.savez(
        OUT / "cubature.npz",
        **out,
        digest=d.digest,
        cal_indices=d.ca,
        test_indices=d.test,
    )
    print(report["holdout"], flush=True)
    write(OUT / "cubature.json", report)


if __name__ == "__main__":
    run(Data())
