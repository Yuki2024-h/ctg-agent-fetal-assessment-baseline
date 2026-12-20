"""Single-record isolation, coverage pooling and ranking behavior."""

import unittest

import numpy as np
import torch

from task3.scales import Predictor, ScaleNet, average_shifts, moments, rank_loss


class ScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_coverage_pooling_ignores_gaps_and_masks_missing_blocks(self):
        x = torch.tensor([[[3.0, 5.0, -70.0, 100.0, -4.0, 7.0, 6.0, 5.0]]])
        coverage = torch.tensor([[[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
        pooled, support = moments(x, coverage, 4)
        torch.testing.assert_close(support, torch.tensor([[[0.5, 0.0]]]))
        torch.testing.assert_close(pooled[0, 0], torch.tensor([4.0, 0.0]))
        self.assertAlmostEqual(pooled[0, 1, 0].item(), np.sqrt(1.0001) - 0.01, places=6)
        self.assertAlmostEqual(pooled[0, 1, 1].item(), 0.0, places=6)

    def test_ranking_loss_is_invariant_to_offsets_and_has_correct_gradient(self):
        z = torch.tensor([0.4, -0.2, 0.9, -0.6], requires_grad=True)
        y = torch.tensor([0, 1, 0, 1])
        value = rank_loss(z, y)
        torch.testing.assert_close(value, rank_loss(z + 3.0, y))
        value.backward()
        assert z.grad is not None
        self.assertTrue((z.grad[y == 1] < 0).all())
        self.assertTrue((z.grad[y == 0] > 0).all())
        self.assertEqual(rank_loss(z, torch.ones_like(y)).item(), 0.0)

    def test_current_window_only_and_zero_coverage(self):
        model = Predictor({"net": ScaleNet().state_dict()})
        rng = np.random.default_rng(13)
        x = rng.normal(size=(3, 28, 240)).astype(np.float32)
        x[:, -1] = 1
        x[2, -1] = 0
        phase = np.array([-1.0, 1.0, 0.0])
        result = model.logits(None, None, x, phase)
        self.assertTrue(np.isfinite(result).all())
        for i in range(3):
            single = model.logits(None, None, x[i : i + 1], phase[i : i + 1])
            self.assertAlmostEqual(result[i], single[0], places=5)
        x[2] = 0
        np.testing.assert_allclose(result, model.logits(None, None, x, phase))

    def test_shift_views_replicate_own_edges_and_average_logits(self):
        state = {"net": ScaleNet().state_dict()}
        plain = Predictor(state)
        shifted = Predictor({**state, "radius": 2})
        x = np.random.default_rng(72).normal(size=(2, 28, 240)).astype(np.float32)
        x[:, -1] = 1
        x[0, :4, 0] = -10
        x[1, :4, -1] = 10
        phase = np.array([1.0, -1.0])
        padded = np.pad(x, ((0, 0), (0, 0), (2, 2)), mode="edge")
        expected = np.mean(
            [plain.logits(None, None, padded[:, :, i : i + 240], phase) for i in range(5)], axis=0
        )
        result = shifted.logits(None, None, x, phase)
        np.testing.assert_allclose(result, expected, atol=1e-6)
        np.testing.assert_allclose(
            result[:1], shifted.logits(None, None, x[:1], phase[:1]), atol=1e-6
        )
        with self.assertRaises(ValueError):
            average_shifts(x, -1, lambda view: view[:, 0, 0])
