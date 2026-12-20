"""Isolation and mixture checks for the missing-context model."""

import unittest

import numpy as np
import torch

from task3.outside import (
    STATES,
    Mixture,
    Predictor,
    marginal,
    objective,
    observations,
    soft_states,
)


class OutsideTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.rng = np.random.default_rng(51)

    def test_gate_integrates_probabilities_before_conversion_to_log_odds(self):
        gate = torch.tensor([[0.0, 1.0], [-2.0, 2.0], [5.0, -4.0]])
        conditional = torch.tensor([[1.0, -4.0], [0.5, 0.5], [100.0, -100.0]])
        expected = (gate.softmax(1) * conditional.sigmoid()).sum(1)
        torch.testing.assert_close(marginal(gate, conditional).sigmoid(), expected)
        self.assertTrue(torch.isfinite(marginal(gate, conditional)).all())

    def test_training_states_are_normalized_and_repeatable(self):
        hidden = self.rng.normal(size=(64, 24))
        first = soft_states(hidden)
        self.assertEqual(first.shape, (64, STATES))
        np.testing.assert_allclose(first.sum(1), 1, atol=2.0e-7)
        np.testing.assert_array_equal(first, soft_states(hidden))

    def test_control_does_not_use_outside_targets(self):
        z = torch.randn(4, requires_grad=True)
        gate = torch.randn(4, STATES, requires_grad=True)
        cond = torch.randn(4, STATES, requires_grad=True)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        target = torch.softmax(torch.randn_like(gate), 1)
        pred = (z, gate, cond)
        torch.testing.assert_close(
            objective(pred, y, target, True), objective(pred, y, target * 0, True)
        )
        objective(pred, y, target, False).backward()
        for value in pred:
            assert value.grad is not None
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_single_window_and_unknown_phase(self):
        x = self.rng.normal(size=(3, 339)).astype(np.float32)
        t = self.rng.normal(size=(3, 28, 240)).astype(np.float32)
        a = np.array([-1.0, 0.0, 1.0])
        obs = observations(x, t, a)
        width = obs.shape[1]
        model = Predictor(
            {
                "center": torch.zeros(width),
                "scale": torch.ones(width),
                "nets": [Mixture(width).state_dict()],
            }
        )
        batch = model.logits(None, x, t, a)
        self.assertTrue(np.isfinite(batch).all())
        for i in range(3):
            sl = slice(i, i + 1)
            single = model.logits(None, x[sl], t[sl], a[sl])
            np.testing.assert_allclose(batch[sl], single, atol=1.0e-6)
        # The boundary features should agree for mirrored windows and opposite phases.
        mirror = observations(x, t[:, :, ::-1], -a)
        np.testing.assert_array_equal(obs[:, -168:], mirror[:, -168:])
