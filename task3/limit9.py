"""Retrospective ordering diagnostics for frozen single-window scores. No model fitting."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .context8 import auc
from .refine import write
from .research import Data
from .stage9 import OUT


def collect(d, part):
    idx = d.ca if part == "cal" else d.test
    scores = {}
    for name, fields in (
        ("prior", ("",)),
        ("conditional_normal", ("student", "front")),
        ("conditional", ("student", "control")),
        ("conditional_projection", ("student", "front")),
        ("impulse", ("all", "early")),
        ("copula", ("all", "early")),
        ("influence", ("",)),
        ("slack", ("all", "early", "control")),
        ("adapt", ("",)),
        ("forest", ("all", "early")),
    ):
        with np.load(OUT / f"{name}.npz") as data:
            if str(data["digest"]) != d.digest or not np.array_equal(
                data[part + "_indices"], idx
            ):
                raise ValueError("Stale scores")
            for field in fields:
                col = field + "_" if field else ""
                scores[name + ("_" + field if field else "")] = data[col + part]
    for name in ("dynamics", "dynamics_residual", "dynamics_weight", "dynamics_path"):
        with np.load(OUT / f"{name}_{part}.npz") as data:
            if str(data["digest"]) != d.digest or not np.array_equal(
                data["indices"], idx
            ):
                raise ValueError("Stale scores")
            scores[name] = data["logits"]
    return scores


def envelope(y, x):
    """An upper bound even with different convex weights on every row."""
    lo = np.sort(x[y == 0].min(1))
    high = x[y == 1].max(1)
    return float(np.searchsorted(lo, high, side="right").mean() / len(lo))


def bound(y, x, depth=2, stop_at=None):
    """For each possible weight prefix count pairs that must be inverted.

    Sort weights in descending order. A weighted margin is a nonnegative sum
    of the cumulative margins. If a prefix has only negative cumulative
    margins and adding every remaining positive term cannot repair its final
    sum, the pair is lost for every completion of this weight order.
    """
    if (
        set(np.unique(y)) != {0, 1}
        or not np.isfinite(x).all()
        or x.ndim != 2
        or len(x) != len(y)
    ):
        raise ValueError("Invalid score matrix")
    if depth not in range(1, 8) or x.shape[1] < depth:
        raise ValueError("Invalid depth")
    pos, neg = x[y == 1], x[y == 0]
    forced = 0
    leftovers = []
    tol = 1e-9
    for i in range(0, len(pos), 64):
        m = (pos[i : i + 64, None, :] - neg[None, :, :]).reshape(-1, x.shape[1])
        top = m.max(1)
        forced += int(np.sum(top < -tol))
        leftovers.append(m[(top >= -tol) & (m.min(1) < -tol)])
    gaps = np.vstack(leftovers).T.copy()
    del leftovers
    positive = np.maximum(gaps, 0).sum(0)
    best = len(positive)
    if stop_at is not None:
        # Stop exploring a prefix once it alone rules out the requested AUROC.
        if not 0 < stop_at < 1:
            raise ValueError("Invalid target")
        best = min(
            best, max(0, int(np.ceil((1.0 - stop_at) * len(pos) * len(neg))) - forced)
        )

    def search(margins, remaining, cumulative, columns, missed, levels):
        nonlocal best
        threshold = -remaining - tol
        for i in columns:
            # If margin i is positive, it has already been included in remaining.
            margin = margins[i]
            count = missed + int(np.count_nonzero(margin < threshold))
            if count >= best:
                continue
            if levels == 1:
                best = count
                continue
            ceiling = remaining + np.minimum(margin, 0.0)
            value = cumulative + margin
            keep = (value < -tol) & (ceiling >= -tol)
            search(
                margins[:, keep].copy(),
                ceiling[keep],
                value[keep],
                columns - {i},
                count,
                levels - 1,
            )

    search(gaps, positive, np.zeros_like(positive), set(range(len(gaps))), 0, depth)
    n = len(pos) * len(neg)
    return {
        "pairs": n,
        "all_wrong": forced,
        "min_forced_losses": forced + best,
        "depth": depth,
        "stop_at": stop_at,
        "upper": 1 - (forced + best) / n,
    }


def simplex_bound(y, x):
    """Stratify by the two largest coordinates and by the remaining mass.

    For leading weights i,j divide by w_j, making w_i >= 1. On pairs where
    margin i is negative, replacing that weight with 1 only helps. At fixed
    remaining mass r each tail weight is at most 1, so the best completion
    fills the largest remaining margins first. Its margin is linear between
    consecutive integer masses. If both ends lose the whole interval loses.
    The w_j=0 case is covered since every pair counted has negative margin i.
    """
    if (
        set(np.unique(y)) != {0, 1}
        or x.ndim != 2
        or x.shape[1] < 3
        or len(x) != len(y)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid margin inputs")
    pos, neg = x[y == 1].astype(float), x[y == 0].astype(float)
    m = x.shape[1]
    shared = 0
    mixed = []
    tol = 1e-9
    for i in range(0, len(pos), 48):
        v = (pos[i : i + 48, None, :] - neg[None, :, :]).reshape(-1, m)
        shared += int(np.sum(v.max(1) < -tol))
        mixed.append(v[(v.max(1) >= -tol) & (v.min(1) < -tol)])
    data = np.vstack(mixed).T.copy()
    del mixed
    total = np.maximum(data, 0.0).sum(0)
    best = len(total)
    for i in range(m):
        capped = total + data[i]
        fixed = int((capped < -tol).sum())
        if fixed >= best:
            continue
        good = (capped >= -tol) & (data[i] < -tol)
        u = data[:, good]
        potential = capped[good]
        for j in range(m):
            if i == j:
                continue
            can_win = potential + np.minimum(u[j], 0.0) >= -tol
            losses = fixed + int(np.sum(~can_win))
            if losses >= best:
                continue
            # No tail weight can repair a pair already counted in losses.
            tail = u[:, can_win]
            start = (tail[i] + tail[j])[:, None]
            tail[[i, j]] = -np.inf
            v = np.sort(tail.T, axis=1)[:, :1:-1]
            sums = np.column_stack([start, start + np.cumsum(v, axis=1)])
            fail = sums < -tol
            best = min(best, losses + int((fail[:, 1:] & fail[:, :-1]).sum(0).min()))
    n = len(pos) * len(neg)
    forced = shared + best
    return {
        "pairs": n,
        "columns": m,
        "all_wrong": shared,
        "min_forced_losses": forced,
        "upper": 1 - forced / n,
    }


def run(d):
    data = collect(d, "test")
    names = []
    values = []
    for name, z in data.items():
        if not any(np.array_equal(z, v) for v in values):
            names.append(name)
            values.append(z)
    x = np.column_stack(values)
    y = d.y[d.test]
    narrow = np.column_stack(
        [
            data[k]
            for k in (
                "prior",
                "conditional_normal_student",
                "conditional_student",
                "conditional_projection_student",
                "dynamics",
                "dynamics_residual",
                "dynamics_weight",
                "dynamics_path",
            )
        ]
    )
    result = {
        "columns": names,
        "frozen": {k: auc(y, data[k]) for k in names},
        "local_envelope_eight": envelope(y, narrow),
        "local_envelope_all": envelope(y, x),
        "fixed": {},
    }
    for key, v in (
        ("logits", x),
        ("probabilities", expit(x + 0.2)),
        ("ranks", rankdata(x, axis=0) / len(y)),
    ):
        summary = bound(y, v, 2)
        result["fixed"][key] = summary
        print(key, summary, flush=True)
    extra = {}
    for name, fields in (
        ("cubature", ("all", "early")),
        ("latent", ("0.0", "0.65")),
        ("minute", ("",)),
    ):
        with np.load(OUT / f"{name}.npz") as archive:
            if str(archive["digest"]) != d.digest or not np.array_equal(
                archive["test_indices"], d.test
            ):
                raise ValueError("Changed evaluation records")
            for field in fields:
                col = field + "_" if field else ""
                extra[name + ("_" + field if field else "")] = archive[col + "test"]
    extended = np.column_stack([x, *extra.values()])
    result["additional"] = {k: auc(y, v) for k, v in extra.items()}
    result["extended_logits"] = bound(y, extended, 7, stop_at=0.879)
    print(result["extended_logits"], flush=True)
    result["simplex_logits"] = simplex_bound(y, extended)
    print(result["simplex_logits"], flush=True)
    write(OUT / "limit.json", result)


if __name__ == "__main__":
    run(Data())
