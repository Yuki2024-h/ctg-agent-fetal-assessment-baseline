"""Task 3 input contracts and overlap-safe grouping. Never use record IDs as features."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from ctg_baseline.io import load_fhr, resolve_path

N = 4800
HALF = N // 2


def read_rows(manifest, root, training=False):
    rows, ids = [], set()
    root = Path(root).resolve()
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rid = row.get("record_id")
            if not rid or not row.get("fhr_path") or rid in ids:
                raise ValueError("Need unique record_id and fhr_path in manifest")
            ids.add(rid)
            # Use only whitelisted inputs. Test rows are never queried for labels.
            wave_path = resolve_path(root, row["fhr_path"]).resolve()
            if not wave_path.is_relative_to(root):
                raise ValueError(f"FHR path outside input root for {rid}")
            item = {"record_id": rid, "path": wave_path}
            if training:
                if row.get("label") not in {"0", "1"}:
                    raise ValueError(f"Bad binary training label for {rid}")
                item["label"] = int(row["label"])
                item["source"] = row.get("patient_id") or row.get("source_record_id") or ""
            rows.append(item)
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def read_wave(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = handle.readline()
            if header.startswith("version https://git-lfs"):
                raise ValueError(f"Git LFS pointer at {path}, fetch the actual waveforms")
            columns = [c.strip().lower() for c in header.split(",")]
            if "fhr" not in columns:
                raise ValueError(f"Missing FHR column in {path}")
            col = columns.index("fhr")
            try:
                x = np.loadtxt(handle, delimiter=",", usecols=col, dtype=np.float32, ndmin=1)
            except ValueError:
                handle.seek(0)
                next(handle)
                # Allow explicitly missing measurements while rejecting corrupt text.
                x = np.array(
                    [
                        float(row[col])
                        if row[col].strip().lower() not in {"", "na", "n/a", "null"}
                        else np.nan
                        for row in csv.reader(handle)
                    ],
                    dtype=np.float32,
                )
    else:
        x = load_fhr(path)
    if x.shape != (N,):
        raise ValueError(f"{path}: expected {N} samples at 4 Hz, got {x.shape}")
    return x


def fingerprints(x):
    """Hash two 10-minute halves. Ignore nearly constant halves to avoid collisions."""
    x = np.asarray(x, dtype="<f4")
    valid = np.isfinite(x) & (x >= 50) & (x <= 210)
    clean = np.where(valid, x, np.float32(0))

    def digest(a):
        return hashlib.blake2b(a.tobytes(), digest_size=16).hexdigest()

    keys = [digest(clean)]
    for half in clean.reshape(2, HALF):
        y = half[half > 0]
        keys.append(digest(half) if len(y) >= HALF // 3 and y.std() > 0.5 else "")
    return keys


def group_windows(keys, sources=None):
    """Connected components of duplicates, exact half overlaps and known sources."""
    parent = list(range(len(keys)))
    seen = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(keys):
        links = [("whole", row[0]), ("half", row[1]), ("half", row[2])]
        if sources is not None:
            links.append(("source", sources[i]))
        for kind, key in links:
            if key:
                j = seen.setdefault((kind, key), i)
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(keys))])


def read_probabilities(root, rid):
    if root is None:
        return None
    if Path(rid).name != rid or "/" in rid or "\\" in rid:
        raise ValueError("Unsafe record_id for segmentation lookup")
    with np.load(Path(root) / (rid + ".npz"), allow_pickle=False) as f:
        return f["probabilities"].astype(np.float32)
