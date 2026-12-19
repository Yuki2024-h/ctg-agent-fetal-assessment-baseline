"""Synthetic data and local checkpoint tests for the interval ensemble."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from task3.cadence import descriptors, phase
from task3.data import N
from task3.diagnostics import limits
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.evaluation import metrics
from task3.fit_intervals import augment
from task3.fusion import adjusted_margin
from task3.selection import select_signal


def sampled(offsets):
    switch = np.isin(np.arange(N - 1) % 11, offsets)
    return (130 + np.r_[0, np.cumsum(switch) % 7]).astype(np.float32)


class UpgradeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.early = sampled([1, 3, 5, 7, 10])
        self.late = sampled([1, 3, 5, 8, 10])
        self.uniform = np.full(N, 140.0)
        self.prob = np.zeros((3, N))
        self.prob[0] = 1

    def test_alignment_and_fallback(self):
        waves = [self.early, self.late, self.uniform, sampled([1, 3, 5, 7, 9]), np.full(N, np.nan)]
        np.testing.assert_array_equal(phase(waves), [-1, 1, 0, 0, 0])
        x, stable = descriptors(waves)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(stable, [True, True, False, False, False])
        self.assertEqual(adjusted_margin(1.5, 0, [0.1, 0.4]), 1.5)

    def test_masks_keep_episodes_and_ignore_missing(self):
        p = self.prob.copy()
        p[0, 240:480] = 0
        p[2, 240:480] = 1
        x = self.uniform.copy()
        x[240:480] -= 25
        x[900] = 185
        f, t = select_signal(x, p)
        self.assertEqual(t.shape, (17, 240))
        self.assertEqual(f["artifact_count"], 1)
        self.assertEqual(f["ev_fall50_max"], 60)
        x[240:480] = np.nan
        f, t = select_signal(x, p)
        self.assertEqual(f["ev_fall_mass"], 0)
        self.assertTrue(np.isfinite(t).all())
        for invalid in [p.T, p * 2, p * np.nan]:
            with self.assertRaises(ValueError):
                select_signal(x, invalid)

    def test_middle_only_verified_training_pairs(self):
        waves = np.zeros((6, N))
        waves[3, 0] = 1
        tokens = np.repeat(np.arange(6)[:, None, None], 240, axis=-1)
        y = np.array([1, 1, 0, 0, 0, 1])
        groups = np.repeat([1, 2, 3], 2)
        view, a, labels, g = augment(tokens, np.tile([-1, 1], 3), y, groups, waves, np.arange(6))
        self.assertEqual(len(view), 7)
        np.testing.assert_array_equal(view[-1, 0], np.repeat([0, 1], 120))
        self.assertEqual((a[-1], labels[-1], g[-1]), (0, 1, 1))

    def test_threshold_limits_respect_ties(self):
        y = np.array([0, 1, 1, 0, 1])
        p = np.array([0.1, 0.2, 0.2, 0.3, 0.4])
        found = limits(y, p)
        for k in ["f1", "normalized_mcc"]:
            self.assertAlmostEqual(found["max_" + k], max(metrics(y, p >= v)[k] for v in p))

    def test_shipped_weights_and_deployment_modes(self):
        folder = Path(__file__).resolve().parents[1] / "task3" / "results"
        report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
        for name in ("events", "hybrid"):
            full = DEFAULT_MODEL.with_name(f"task3_{name}.pt")
            for suffix, path in [("full", full), ("eval", folder / f"{name}_eval.pt")]:
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    report["checkpoint_sha256"][name + "_" + suffix],
                )
            model = RiskModel(full)
            assert model.events is not None
            self.assertEqual(model.events.native is not None, name == "hybrid")
            waves = [self.early, self.late, self.uniform]
            scores = model.predict(waves)
            for batch, w in zip(scores, waves, strict=True):
                self.assertAlmostEqual(
                    batch["risk_probability"], model.run(w)["risk_probability"], places=5
                )
                self.assertEqual(batch["risk_class"], int(batch["risk_probability"] >= 0.5))
            with self.assertRaises(ValueError):
                model.run(self.early, self.prob)
        old = RiskModel(DEFAULT_MODEL.with_name("task3_multiscale.pt"))
        self.assertIsNone(old.events)
        self.assertTrue(0 <= old.run(self.early)["risk_probability"] <= 1)
