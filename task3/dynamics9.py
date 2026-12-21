"""Transfer predictive state dynamics from the final ten minutes into a single record."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .context8 import auc, fit
from .deep_maps import cache
from .deep_readout import describe
from .domain7 import center
from .fusion import risk_logit
from .kernel8 import kernel
from .label_process import ordered_pairs
from .outside import transform
from .quiet_data import LEVEL, cutoff
from .refine import RESULTS, weights, write
from .research import UPGRADE, Data
from .transitions8 import blocks, projection

OUT = Path("runs/task3/v9")


def trajectories(maps, params):
    # Pool local channel dynamics into four consecutive five-minute segments.
    mu, sd, proj = params
    h = blocks(maps).transpose(0, 2, 1)
    z = (((h - mu) / sd).clip(-8, 8) @ proj).clip(-5, 5).reshape(len(h), 4, 15, -1)
    velocity = np.diff(z, axis=2)
    return np.concatenate(
        [
            z.mean(2),
            z.std(2),
            abs(velocity).mean(2),
            z.min(2),
            z.max(2),
            z[:, :, -4:].mean(2) - z[:, :, :4].mean(2),
        ],
        axis=2,
    )


def features(d):
    source = OUT / "dynamics_features.npz"
    state = weights(RESULTS / "tangent_eval.pt")["tangent"]
    if source.exists():
        with np.load(source) as f:
            if str(f["digest"]) != d.digest or not np.array_equal(f["tr"], d.tr):
                raise ValueError("Stale state cache")
            return f["z"], f["t"]
    maps = cache(d)
    proj = projection(maps, d.tr)
    v = state["v"].numpy().astype(np.float32)
    eig, vec = np.linalg.eigh(kernel(v, v, "ntk").astype(float))
    white = (vec / np.sqrt(eig.clip(0.003))).astype(np.float32)
    z, t = [], []
    for j in np.array_split(np.arange(len(d.y)), 300):
        m = maps[j]
        x = transform(
            describe(m, d.x[j], "joint"), state["mu"].numpy(), state["sd"].numpy()
        )
        z.append(kernel(x, v, "ntk") @ white)
        t.append(trajectories(m, proj))
    z, t = np.vstack(z), np.vstack(t)
    np.savez(source, z=z, t=t, tr=d.tr, digest=d.digest)
    return z, t


def standardize(x, tr):
    return (x - x[tr].mean(0)) / x[tr].std(0).clip(0.001)


def predictive_basis(x, y, penalty):
    """Rank directions by explained future variance using a penalized linear operator."""
    coef = solve(
        x.T @ x + penalty * len(x) * np.eye(x.shape[1], dtype=np.float32),
        x.T @ y,
        assume_a="pos",
    )
    e, v = np.linalg.eigh((y.T @ x) @ coef / len(y))
    return coef @ v[:, -24:] / np.sqrt(e[-24:].clip(0.03))


def extension(z, t, tr, p, mode):
    # Only fit-pair coordinates are referenced by the predictive-state learner.
    h = transform(t, *center(t[tr].reshape(-1, t.shape[-1])))
    end = h[:, 2:].mean(1)
    start = h[:, :2].mean(1)
    delta = end - start
    slope = h[:, 3] - h[:, 2]
    if mode == "trajectory":
        return np.column_stack([delta, slope])
    state = np.column_stack([z * 36, start * 0.45, end * 0.45, slope * 0.25]).astype(
        np.float32
    )
    state -= state[tr].mean(0)
    i, j = p.T
    future = end[j]
    if mode == "drift":
        future = future - end[i]
    elif mode == "backward":
        i, j = j, i
        future = start[j]
    elif mode == "control":
        future = future[np.random.default_rng(7231).permutation(len(i))]
    future = future - future.mean(0)
    op = predictive_basis(state[i], future, 0.35)
    a = standardize(state @ op, tr).clip(-4, 4)
    # Interactions express state-dependent heterogeneity without a second input.
    cross = np.triu_indices(16)
    q = a[:, cross[0]] * a[:, cross[1]]
    return np.column_stack([a, 0.4 * q, 0.4 * a[:, :16] * delta[:, :16]])


def evaluate(d, idx, s):
    return {
        name: auc(d.y[idx][m], s[m])
        for name, m in (
            ("all", np.ones(len(s), bool)),
            ("early", d.phase[idx] < 0),
            ("late", d.phase[idx] > 0),
            ("quiet", d.x[idx, LEVEL] <= cutoff(d)),
        )
    }


def projected_innovations(base, t, p, y, groups, public):
    """Cross-fit unpredictable terminal dynamics from the fit partition alone."""
    from scipy.special import expit

    from .deep_oof import folds

    i, j = p.T
    # Final ten minutes appear in the late view only. Public risk is a
    # fixed soft signal, included as a contrast with the dynamic readout.
    f = t[j, 2:].reshape(len(j), -1)
    z = t[i].reshape(len(i), -1)
    late = np.column_stack([f, expit(public[j]), np.tanh(public[j]), public[j]])
    early = np.column_stack([base[i, :1280], z])
    correction = np.zeros((len(i), 3))
    for train, valid in folds(groups[i]):
        x = transform(early, *center(early[train]))
        h = transform(late, *center(late[train]))
        # Two-stage ridge projection estimates the residual y innovation
        # explained by each set of unavailable future states.
        gram = x[train].T @ x[train]
        cross = x[train].T @ np.column_stack([y[train] - 0.5, h[train]]).astype(
            np.float32
        )
        coef = solve(
            gram + len(train) * np.eye(len(gram), dtype=np.float32) * 1.8,
            cross,
            assume_a="pos",
        )
        predicted = x @ coef
        delta = h - predicted[:, 1:]
        residual = y[train] - 0.5 - predicted[train, 0]
        for k, v in enumerate((delta[:, :-3], delta[:, -3:], delta)):
            gram = v[train].T @ v[train]
            w = solve(
                gram + len(train) * np.eye(len(gram), dtype=np.float32) * 0.125,
                v[train].T @ residual,
                assume_a="pos",
            )
            correction[valid, k] = (v[valid] @ w).clip(-0.65, 0.65)
    return correction


def correction_targets(sign, adjust, dose):
    """Return early-view soft labels only. Later windows retain their labels."""
    wrong = np.maximum(0, -sign[:, None] * adjust)
    for i, kind in enumerate(("motion", "risk", "both")):
        if dose:
            for strength in (1.0, 2.0, 4.0):
                consistency = 1 - (strength * wrong[:, i]).clip(0, 0.9)
                yield f"{kind}_{strength}", 0.5 + 0.5 * sign * consistency
        else:
            for strength in (0.4, 0.85):
                yield (
                    f"{kind}_{strength}",
                    np.clip(0.5 + 0.5 * sign - strength * adjust[:, i], 0.0, 1.0),
                )
    if dose:
        for name, signal in (
            ("consensus", wrong[:, :2].min(1)),
            ("union", wrong[:, :2].max(1)),
        ):
            yield name, 0.5 + 0.5 * sign * (1 - (2 * signal).clip(0, 0.9))
    else:
        for name, confidence in (
            ("surprise", 1 - abs(adjust[:, 2])),
            ("aligned", 1 + adjust[:, 2] * sign),
        ):
            yield name, 0.5 + 0.5 * sign * np.clip(confidence, 0.3, 1.0)


def orthogonal(d, base, t, p, dose):
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    early = p[:, 0]
    y = d.y[early].astype(float)
    adjust = projected_innovations(base, t, p, y, d.groups, public)
    cal = {}
    predictions = {}
    positions = np.searchsorted(d.tr, early)
    if not np.array_equal(d.tr[positions], early):
        raise ValueError("Expected early windows inside the ordered fit split")
    for name, soft in correction_targets(2 * y - 1, adjust, dose):
        target = d.y[d.tr].astype(float)
        target[positions] = soft
        b = fit(base[d.tr], target, 0.000015)
        pred = base @ b[:-1] + b[-1]
        cal[name] = evaluate(d, d.ca, pred[d.ca])
        predictions[name] = pred
        print(name, cal[name], flush=True)
    summarize(d, "weight" if dose else "residual", cal, predictions)


def summarize(d, prefix, cal, predictions):
    choice = max(cal, key=lambda k: cal[k]["all"] + cal[k]["early"])
    report = {
        "calibration": cal,
        "choice": choice,
        "test": evaluate(d, d.test, predictions[choice][d.test]),
    }
    for key, idx in (("cal", d.ca), ("test", d.test)):
        np.savez(
            OUT / f"dynamics_{prefix}_{key}.npz",
            indices=idx,
            digest=d.digest,
            logits=predictions[choice][idx],
        )
    write(OUT / f"dynamics_{prefix}.json", report)
    print(prefix, choice, report["test"], flush=True)


def codebook(tokens, tr, n):
    """Learn a fit-only vocabulary for 20-second waveform and event states."""
    from scipy.cluster.vq import kmeans2, vq

    def rows(batch):
        h = batch[
            :, [0, 1, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 23, 26, 27]
        ].astype(np.float32)
        return (
            h.reshape(len(batch), -1, 60, 4)
            .mean(3)
            .transpose(0, 2, 1)
            .reshape(-1, h.shape[1])
        )

    rng = np.random.default_rng(167)
    x = rows(tokens[rng.choice(tr, min(1200, len(tr)), replace=False)])
    mu = x.mean(0)
    sd = x.std(0).clip(0.03)
    vocab, _ = kmeans2(((x - mu) / sd).clip(-4, 4), n, iter=12, minit="++", rng=167)

    def quantize(batch):
        return vq(((rows(batch) - mu) / sd).clip(-4, 4), vocab)[0].reshape(
            len(batch), 60
        )

    return np.vstack([quantize(u) for u in np.array_split(tokens, 120)])


def markov(train_pairs, label, states, phase, n):
    # Learn two phase-conditioned path distributions over the observed 30 minutes.
    # A held-out score uses only its own 20 minutes and local sampling phase.
    seq = np.column_stack([train_pairs[:, 0], train_pairs[:, 1, 30:]])
    scores = []
    for lag in (1, 3, 6, 12):

        def frequencies(rows, lag=lag):
            ids = rows[:, :-lag] * n + rows[:, lag:]
            slots = (np.arange(lag, 90) // 30) * n * n
            counts = np.bincount((ids + slots).ravel(), minlength=3 * n * n).reshape(
                3, n, n
            )
            return (counts + 1) / (counts.sum(-1, keepdims=True) + n)

        odds = np.log(frequencies(seq[label == 1]) / frequencies(seq[label == 0]))
        slots = (np.arange(lag, 60)[None, :] // 30) + (phase[:, None] > 0)
        r = odds[slots, states[:, :-lag], states[:, lag:]]
        for chunk in np.array_split(r, 2, axis=1):
            scores.extend([chunk.mean(1), chunk.std(1), chunk.min(1), chunk.max(1)])
    return np.column_stack(scores).astype(np.float32)


def path_study(d, base, p):
    from .deep_oof import folds

    cal = {}
    predictions = {}
    for n in (16, 40):
        states = codebook(d.tokens, d.tr, n)
        score = np.empty((len(states), 32), np.float32)
        for fit_idx, va in folds(d.groups[p[:, 0]]):
            j = p[va].ravel()
            score[j] = markov(
                states[p[fit_idx]], d.y[p[fit_idx, 0]], states[j], d.phase[j], n
            )
        j = np.r_[d.ca, d.test]
        score[j] = markov(states[p], d.y[p[:, 0]], states[j], d.phase[j], n)
        score = transform(score, *center(score[d.tr]))
        for gain in (0.008, 0.025, 0.06):
            key = f"states{n}_{gain}"
            h = np.column_stack(
                [base, gain * score, gain * 0.45 * score * d.phase[:, None]]
            )
            b = fit(h[d.tr], d.y[d.tr], 0.000015)
            pred = h @ b[:-1] + b[-1]
            del h
            predictions[key] = pred
            cal[key] = evaluate(d, d.ca, pred[d.ca])
            print(key, cal[key], flush=True)
    summarize(d, "path", cal, predictions)


def run(d, residual=False, dose=False, path=False):
    OUT.mkdir(parents=True, exist_ok=True)
    z, t = features(d)
    tr = d.tr
    p = ordered_pairs(d, tr)
    public = risk_logit(np.load(UPGRADE / "public.npy"))
    if z.shape[1] != 1280:
        raise ValueError("Expected the V8 evaluation kernel basis")
    a = d.phase
    base = np.column_stack(
        [z, 0.35 * a[:, None] * z, 0.23 * public, 0.23 * public * a, 0.18 * a]
    ).astype(np.float32)
    if residual or dose or path:
        forward = extension(z, t, tr, p, "trajectory")
        base = np.column_stack(
            [base, 0.008 * forward, 0.008 * 0.45 * a[:, None] * forward]
        )
        if path:
            path_study(d, base, p)
        else:
            orthogonal(d, base, t, p, dose)
        return
    calibrations = {}
    predictions = {}
    for mode in ("base", "trajectory", "forward", "drift", "backward", "control"):
        extra = extension(z, t, tr, p, mode) if mode != "base" else None
        for gain in (0.0,) if extra is None else (0.002, 0.008):
            x = (
                base
                if extra is None
                else np.column_stack(
                    [base, gain * extra, gain * 0.45 * a[:, None] * extra]
                )
            )
            b = fit(x[tr], d.y[tr], 0.000015)
            key = f"{mode}_{gain}"
            pred = x @ b[:-1] + b[-1]
            predictions[key] = pred
            calibrations[key] = evaluate(d, d.ca, pred[d.ca])
            print(key, calibrations[key], flush=True)
            del x
    candidates = [
        k for k in predictions if k.startswith(("forward", "drift", "backward"))
    ]
    choice = max(
        candidates, key=lambda k: calibrations[k]["all"] + calibrations[k]["early"]
    )
    control = max(
        [k for k in predictions if k.startswith("control")],
        key=lambda k: calibrations[k]["all"] + calibrations[k]["early"],
    )
    local = max(
        [k for k in predictions if k.startswith("trajectory")],
        key=lambda k: calibrations[k]["all"] + calibrations[k]["early"],
    )
    report = {
        "choice": choice,
        "local": local,
        "control": control,
        "scope": "Single-record inference. Fit pairs learn future or past activation trajectories. Select on calibration sum of overall and early AUROC.",
        "calibration": calibrations,
        "test": {},
    }
    write(OUT / "dynamics_frozen.json", report)
    for name, key in (
        ("base", "base_0.0"),
        ("selected", choice),
        ("shuffled", control),
        ("local", local),
    ):
        report["test"][name] = evaluate(d, d.test, predictions[key][d.test])
    for key, idx in (("cal", d.ca), ("test", d.test)):
        np.savez(
            OUT / f"dynamics_{key}.npz",
            indices=idx,
            digest=d.digest,
            logits=predictions[choice][idx],
            base=predictions["base_0.0"][idx],
            local=predictions[local][idx],
            control=predictions[control][idx],
        )
    print(choice, report["test"], flush=True)
    write(OUT / "dynamics.json", report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residual", action="store_true")
    group.add_argument("--dose", action="store_true")
    group.add_argument("--path", action="store_true")
    args = parser.parse_args()
    run(Data(), args.residual, args.dose, args.path)
