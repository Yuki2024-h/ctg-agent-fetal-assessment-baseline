"""Shared definitions for the low-variability experiments."""

from pathlib import Path

import numpy as np

from .research import CACHE

OUT = Path("runs/task3/quiet")
LEVEL = 5


def cutoff(d):
    """Use the original fit-fold split point in every evaluation and deployment run."""
    with np.load(CACHE) as source:
        if source["names"][LEVEL] != "level_std" or str(source["wave_sha256"]) != d.digest:
            raise ValueError("Mismatch between research cache and original features")
    return float(np.median(d.x[d.tr, LEVEL]))
