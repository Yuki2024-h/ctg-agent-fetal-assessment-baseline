"""Hard-ranking isolation, uncertainty, and single-record contracts."""

import unittest

import numpy as np
import torch

from task3.hard import (
    Predictor,
    Ranker,
    descriptors,
    global_design,
    global_fit,
    match_cost,
    mine,
    ranking,
    trust,
)


class HardRankingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.rng = np.random.default_rng(143)

    def test_group_confidence_excludes_both_views(self):
        x = self.rng.normal(size=(48, 12))
        g = np.arange(48) // 2
        y = g % 2
        original = trust(x, y, g)
        changed = y.copy()
        changed[:2] = 1 - changed[:2]
        revised = trust(x, changed, g)
        self.assertTrue(torch.equal(original[::2], original[1::2]))
        # Reversing a group's label reverses confidence without changing its own fit.
        torch.testing.assert_close(original[:2] + revised[:2], torch.full((2,), 1.15))
        changed[0] = 1 - changed[0]
        with self.assertRaises(ValueError):
            trust(x, changed, g)
        with self.assertRaises(ValueError):
            trust(x, y, np.ones_like(g))

    def test_cost_matches_phase_and_variability(self):
        phase = torch.tensor([-1, -1, -1, 1])
        quiet = torch.tensor([True, True, False, True])
        distance = match_cost(torch.zeros(4, 13), phase, quiet)
        self.assertTrue(torch.isinf(distance[0, 2:]).all())
        self.assertEqual(float(distance[0, 1]), 0.0)
        z = torch.tensor([-0.25, 0.25, 0.3, 0.4], requires_grad=True)
        loss = ranking(z, torch.tensor([1.0, 0.0, 0.0, 0.0]), distance, torch.ones(4))
        loss.backward()
        assert z.grad is not None
        self.assertLess(float(z.grad[0]), 0.0)
        self.assertGreater(float(z.grad[1]), 0.0)
        self.assertTrue((z.grad[2:] == 0).all())

    def test_empty_or_single_class_candidates(self):
        labels = torch.tensor([0.0, 1.0, 0.0])
        for y in (labels, torch.zeros(3), torch.ones(3)):
            z = torch.ones(3, requires_grad=True)
            loss = ranking(z, y, torch.full((3, 3), torch.inf), torch.ones(3))
            loss.backward()
            self.assertEqual(float(loss.detach()), 0.0)
            assert z.grad is not None
            self.assertTrue((z.grad == 0).all())

    def test_semi_hard_selection_rejects_extreme_violations(self):
        z = torch.tensor([0.3, 0.8, 0.7, 0.4, 0.3, -0.6, 10.0], requires_grad=True)
        y = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ranking(z, y, torch.zeros(7, 7), torch.ones(7)).backward()
        assert z.grad is not None
        self.assertEqual(float(z.grad[-1]), 0.0)
        self.assertGreater(float(z.grad[1]), 0.0)

    def test_deployment_independent_of_batch_and_context(self):
        x = self.rng.normal(size=(4, 339)).astype(np.float32)
        t = self.rng.normal(size=(4, 28, 240)).astype(np.float32)
        a = np.array([-1.0, 1.0, 0.0, 1.0])
        n = descriptors(x, t).shape[1]
        model = Predictor(
            {
                "center": torch.zeros(n),
                "scale": torch.ones(n),
                "nets": [Ranker(n).state_dict()],
            }
        )
        batch = model.logits(None, x, t, a)
        one = model.logits(None, x[:1], t[:1], a[:1])
        np.testing.assert_allclose(one, batch[:1], atol=1e-6)
        self.assertEqual(batch.shape, (4,))
        self.assertTrue(np.isfinite(batch).all())

    def test_global_mining_keeps_matched_pairs_and_supports_singletons(self):
        y = np.tile([0, 1], 12)
        a = np.repeat([-1.0, 1.0], 12)
        q = np.arange(len(y)) < 7
        z = self.rng.normal(size=len(y))
        p, n = mine(z, y, a, q, self.rng, 0.05)
        self.assertTrue(np.all(y[p] > y[n]))
        start = 4 * len(y)
        np.testing.assert_array_equal(a[p[start:]], a[n[start:]])
        np.testing.assert_array_equal(q[p[start:]], q[n[start:]])
        x = np.column_stack([y * 2 - 1, z])
        fitted = global_fit(x, y, a, q)
        scores = global_design(x, a) @ fitted
        self.assertGreater(scores[y == 1].min(), scores[y == 0].max())
