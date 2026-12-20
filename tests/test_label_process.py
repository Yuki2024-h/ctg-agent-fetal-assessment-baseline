"""Synthetic checks for group supervision and standalone inference."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from task3.label_process import (
    GroupNet,
    Predictor,
    context,
    join_slots,
    objective,
    ordered_pairs,
    profile,
)


class LabelProcessTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_only_requested_pairs_are_verified(self):
        d = SimpleNamespace(
            groups=np.array([7, 8, 7, 8]),
            phase=np.array([1, -1, -1, 1]),
            y=np.array([0, 1, 0, 1]),
            waves=np.full((4, 4800), 135.0),
        )
        d.waves[1, -1] = 110
        idx = np.array([0, 2])
        np.testing.assert_array_equal(ordered_pairs(d, idx), [[2, 0]])
        with self.assertRaisesRegex(ValueError, "overlap"):
            ordered_pairs(d, np.arange(4))
        with self.assertRaisesRegex(ValueError, "two windows"):
            ordered_pairs(d, idx[:1])
        d.y[2] = 1
        with self.assertRaisesRegex(ValueError, "labels"):
            ordered_pairs(d, idx)
        d.y[2] = 0
        d.phase[2] = 1
        with self.assertRaisesRegex(ValueError, "phase"):
            ordered_pairs(d, idx)

    def test_common_slot_has_unit_weight(self):
        x = torch.arange(8.0).reshape(4, 2, 1).requires_grad_()
        h = join_slots(x)
        torch.testing.assert_close(h.squeeze(-1), torch.tensor([[0.0, 1.5, 3.0], [4.0, 5.5, 7.0]]))
        h.sum().backward()
        assert x.grad is not None
        torch.testing.assert_close(x.grad.flatten(), torch.tensor([1.0, 0.5, 0.5, 1.0] * 2))

    def test_event_profile_counts_each_training_pair_once(self):
        d = SimpleNamespace(
            tr=np.arange(8),
            groups=np.repeat(np.arange(5), 2),
            phase=np.tile([-1, 1], 5),
            y=np.repeat([1, 1, 0, 0, 1], 2),
            waves=np.full((10, 4800), 140.0),
            tokens=np.zeros((10, 28, 240)),
        )
        d.tokens[0, 21, :120] = 1.0
        d.tokens[3, 21, 120:] = 1.0
        d.tokens[4, 21, 120:] = 1.0
        d.tokens[8:] = 1.0
        report = profile(d)
        self.assertEqual(report["groups"], 4)
        self.assertEqual(report["positives"], 2)
        bins = report["deceleration"]["patterns"]
        for key in ("100", "010", "001", "000"):
            self.assertEqual(bins[key]["n"], 1)
        self.assertEqual(bins["001"]["rate"], 1.0)
        self.assertEqual(bins["010"]["rate"], 0.0)
        self.assertIsNone(bins["111"]["rate"])

    def test_context_is_calibration_only_and_uses_joint_weights(self):
        d = SimpleNamespace(
            ca=np.arange(4),
            digest="mock",
            groups=np.repeat(np.arange(3), 2),
            phase=np.tile([-1.0, 1.0], 3).astype(np.float32),
            y=np.repeat([1, 0, 1], 2),
            waves=np.full((6, 4800), 140.0),
            tokens=np.zeros((6, 28, 240), np.float32),
            x=np.zeros((6, 339)),
        )
        d.waves[4, -1] = 0
        d.x[0, 5] = 8
        state = {"control": False, "digest": d.digest, "net": GroupNet().state_dict()}
        with (
            TemporaryDirectory() as tmp,
            patch("task3.label_process.OUT", Path(tmp)),
            patch("task3.label_process.cutoff", return_value=7.0),
        ):
            path = Path(tmp) / "dev_label_process.pt"
            torch.save(state, path)
            report = context(d)
            self.assertEqual(report["groups"], 2)
            self.assertEqual(report["quiet_windows"], 3)
            self.assertEqual(report["auroc_per_group"]["three_slots"], 0.5)
            torch.save({**state, "control": True}, path)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                context(d)

    def test_unknown_phase_and_batch_independence(self):
        rng = np.random.default_rng(417)
        x = rng.normal(size=(4, 28, 240)).astype(np.float32)
        x[:, -1] = 1
        x[:3] = x[0]
        x[3] = 0
        model = Predictor({"net": GroupNet().state_dict()})
        phase = np.array([-1.0, 1.0, 0.0, 0.0])
        p = model.logits(None, None, x, phase)
        self.assertTrue(np.isfinite(p).all())
        self.assertAlmostEqual(float(p[2]), float(0.5 * (p[0] + p[1])), places=6)
        for i in range(4):
            q = model.logits(None, None, x[i : i + 1], phase[i : i + 1])
            self.assertAlmostEqual(float(p[i]), float(q[0]), places=5)

    def test_ranking_direction_and_one_class_batches(self):
        for target in ([0.0, 1.0], [0.0, 0.0], [1.0, 1.0]):
            y = torch.tensor(target)
            z = torch.zeros(2, requires_grad=True)
            objective(z, y).backward()
            assert z.grad is not None
            self.assertTrue(torch.all(z.grad * (1 - 2 * y) > 0))
