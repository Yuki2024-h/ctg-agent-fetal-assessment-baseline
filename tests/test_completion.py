"""Check generated trajectory direction, masking and single-record isolation."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from task3.completion import Completion, Predictor, boundary, marginal, targets


class CompletionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_only_unobserved_samples_targeted(self):
        wave = np.full((2, 4800), 140.0, np.float32)
        wave[0, :2400] = np.repeat(100 + np.arange(120) / 3, 20)
        wave[1, 2400:] = np.repeat(120 + np.arange(120) / 3, 20)
        d = SimpleNamespace(
            waves=wave, phase=np.array([-1, 1]), y=np.ones(2), groups=np.ones(2)
        )
        curves, valid = targets(d, np.array([1, 0]))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(curves[0], wave[0, :2400:20][::-1], atol=1.0e-4)
        np.testing.assert_allclose(curves[1], wave[1, 2400::20], atol=1.0e-4)
        wave[0, :20] = 0
        _, valid = targets(d, np.array([1, 0]))
        self.assertFalse(valid[0, -1])
        wave[1, 2] = 131
        with self.assertRaises(ValueError):
            targets(d, np.array([1, 0]))

    def test_persistence_boundary_and_missingness(self):
        t = np.zeros((4, 28, 240), np.float32)
        t[:3, 10, :] = 1
        t[:, 0, :12] = -0.5
        t[:, 0, -12:] = 1.0
        np.testing.assert_allclose(
            boundary(t, np.array([-1, 1, 0, 1])), [160, 130, 145, 140]
        )

    def test_average_draw_probabilities(self):
        z = torch.tensor([[1.0, -2.0, 0.3], [-100.0, 200.0, 42.0]])
        torch.testing.assert_close(marginal(z).sigmoid(), z.sigmoid().mean(1))

    def test_draws_are_deterministic_and_record_local(self):
        model = Completion(1179)
        state = {
            "nets": [model.state_dict()],
            "control": False,
            "center": torch.zeros(1179),
            "scale": torch.ones(1179),
            "mean": torch.zeros(120),
            "std": torch.full((120,), 0.2),
        }
        predict = Predictor(state)
        rng = np.random.default_rng(33)
        x = rng.normal(size=(2, 339)).astype(np.float32)
        t = rng.normal(size=(2, 28, 240)).astype(np.float32)
        t[:, 10] = 1.0
        a = np.array([0.0, -1.0])
        batch, curves = predict.infer(x, t, a)
        single, draws = predict.infer(x[:1], t[:1], a[:1])
        assert curves is not None and draws is not None
        self.assertEqual(curves.shape, (2, 12, 120))
        self.assertGreater(float(curves.std(1).mean()), 0.1)
        np.testing.assert_allclose(batch[:1], single, atol=1.0e-6)
        np.testing.assert_allclose(curves[:1], draws, atol=1.0e-4)
        self.assertTrue(np.all((curves >= 50) & (curves <= 210)))
        self.assertIsNone(Predictor({**state, "control": True}).infer(x, t, a)[1])
