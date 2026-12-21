"""Rank diagnostics, numerical objectives and single-window inference contracts."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import expit

from task3.cadence import phase
from task3.crop9 import timeline
from task3.cubature9 import sigma_points
from task3.deep_maps import CUTS
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.evaluation import metrics
from task3.influence9 import signatures
from task3.innovation9 import loss_fn
from task3.limit9 import bound, simplex_bound
from task3.marginal9 import Marginal
from task3.minute9 import Minute, combine, minutes
from task3.normal9 import quadrature
from task3.phase9 import ordered_bound
from task3.slack9 import objective
from task3.stage9 import probes, states
from task3.transport9 import slices
from task3.visibility9 import endpoints


class Diagnostics(unittest.TestCase):
    def test_ordered_bound_vs_enumeration(self):
        rng = np.random.default_rng(13)
        a = np.array([-1, 1, -1, 1, 1, -1, 1])
        for _ in range(12):
            y = rng.permutation([0, 1, 0, 0, 1, 1, 1])
            z = rng.normal(size=len(y))
            order = np.argsort(z)
            high = 0
            for positions in itertools.combinations(range(len(y)), 3):
                pos = np.zeros(len(y), bool)
                pos[list(positions)] = True
                ranking = np.empty(len(y))
                for flag, keep in ((-1, pos), (1, ~pos)):
                    ranking[order[a[order] == flag]] = np.flatnonzero(keep)
                high = max(high, metrics(y, expit(ranking))["auroc"])
            self.assertAlmostEqual(high, ordered_bound(y, a, z))
        with self.assertRaises(ValueError):
            ordered_bound(np.ones(len(a)), a, np.zeros(len(a)))

    def test_convex_upper_bounds(self):
        rng = np.random.default_rng(672)
        for m in (3, 5):
            y = rng.permutation([0, 1] * 8)
            for x in (
                rng.normal(size=(16, m)),
                rng.integers(-1, 2, (16, m)).astype(float),
                np.zeros((16, m)),
            ):
                weights = np.vstack(
                    [np.eye(m), rng.dirichlet(np.ones(m), 160), np.ones(m) / m]
                )
                best = max(metrics(y, expit(x @ w))["auroc"] for w in weights)
                for depth in (1, 2, 3):
                    self.assertGreaterEqual(bound(y, x, depth)["upper"], best)
                self.assertGreaterEqual(simplex_bound(y, x)["upper"], best)
        with self.assertRaises(ValueError):
            bound(y, x * np.nan)

    def test_all_zero_innovation_reduces_to_original_loss(self):
        z = torch.tensor([1.0, -0.7, -0.2, 0.8])
        a = torch.tensor([-1.0, -1.0, 1.0, 1.0])
        y = torch.tensor([0.0, 1.0, 1.0, 0.0])
        reference = torch.nn.functional.binary_cross_entropy_with_logits(
            z, y, weight=1.0 - 0.25 * a
        )
        for mode in ("direct", "weak", "strong", "asymmetric", "offset"):
            torch.testing.assert_close(
                loss_fn(z, a, y, torch.zeros_like(z), mode), reference
            )

    def test_disjoint_endpoint_forecast_targets(self):
        pair = np.array([[0, 1]])
        signals = np.full((2, 4800), 137.0, dtype=float)
        signals[0, :2400] = 129
        signals[1, 2400:] = 153
        signals[1, 2500] = 0
        n, mean, sd = endpoints(signals, pair)
        np.testing.assert_array_equal(n, [2399, 2400])
        np.testing.assert_array_equal(mean, [153, 129])
        np.testing.assert_array_equal(sd, [0, 0])
        signals[0, 2400:] = signals[1, :2400] = 125.0
        for first, second in zip((n, mean, sd), endpoints(signals, pair), strict=True):
            np.testing.assert_array_equal(first, second)

    def test_transport_slices_only_use_one_row(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(4, 20, 12))
        proj = rng.normal(size=(12, 3))
        np.testing.assert_allclose(slices(x, proj)[2], slices(x[2:3], proj)[0])

    def test_shifted_training_timeline(self):
        source = torch.arange(60).reshape(2, 30, 1).float()
        early, late = source[:, :20], source[:, 10:]
        torch.testing.assert_close(timeline(early, late), source)
        altered = timeline(early, late + 1)
        torch.testing.assert_close(altered[:, :11], source[:, :11])
        torch.testing.assert_close(altered[:, 19:], source[:, 19:] + 1)

    def test_bounds_against_exhaustive_prefixes(self):
        rng = np.random.default_rng(845)
        x = rng.normal(size=(17, 6))
        y = np.arange(17) % 2
        gap = (x[y == 1, None] - x[y == 0]).reshape(-1, 6)
        losses = min(
            int(np.sum(np.all(np.cumsum(gap[:, perm], axis=1) < 0.0, axis=1)))
            for perm in itertools.permutations(range(6))
        )
        self.assertEqual(bound(y, x, 6)["min_forced_losses"], losses)
        self.assertLessEqual(bound(y, x, 6, stop_at=0.99)["min_forced_losses"], losses)

    def test_privileged_ranking_gradient(self):
        z = np.array([-0.1, 0.2, 0.4, -0.5])
        y = np.array([1, 0, 1, 0])
        pairs = (np.array([0, 2, 0]), np.array([3, 1, 1]), np.array([0.2, -0.8, 0.4]))

        def loss(u):
            return objective(u, y, pairs, 0.7, 3.0)

        approx = [(loss(z + d)[0] - loss(z - d)[0]) / 2e-6 for d in np.eye(4) * 1e-6]
        np.testing.assert_allclose(approx, loss(z)[1], atol=1e-8)

    def test_integration(self):
        mu = np.array([[0.2, 0.1], [-0.3, 0.5]])
        mom = mu[:, :, None] * mu[:, None, :] + np.array([[1.0, 0.3], [0.3, 2.0]])
        points = sigma_points(mu, mom)
        np.testing.assert_allclose(points.mean(1), mu)
        np.testing.assert_allclose(points.transpose(0, 2, 1) @ points / 4, mom)
        z = np.array([[1.0, 1.0, 0.0, 0.0], [-2.0, -2.0, 1.0, 8.0]])
        a = np.array([1, -1])
        np.testing.assert_allclose(quadrature(z, a, np.zeros((2, 3))), z[:, 0])
        impact = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        z[:, :3] = 0.0
        np.testing.assert_allclose(quadrature(z, a, impact), 0.0, atol=1e-14)

    def test_probes_and_minutes_are_per_record(self):
        rng = np.random.default_rng(37)
        maps = rng.normal(size=(3, CUTS[-1], 60)).astype(np.float32)
        axes = [
            (torch.zeros(b - a), torch.eye(b - a, 8))
            for a, b in itertools.pairwise(CUTS)
        ]
        heads = states()
        for f, params in ((minutes, axes), (probes, heads)):
            np.testing.assert_allclose(
                f(maps, params)[1:2], f(maps[1:2], params), atol=1e-5
            )
        self.assertEqual(minutes(maps, axes).shape, (3, 20, 304))
        with self.assertRaises(ValueError):
            signatures(torch.nn.Identity(), torch.ones(1), torch.ones(1))

    def test_mismatched_parent(self):
        with self.assertRaises(ValueError):
            Marginal(
                {
                    "source": "other",
                    "full": True,
                    "student": {"full": True, "source": "old"},
                }
            )
        with (
            patch("task3.minute9.digest", return_value="original"),
            self.assertRaises(ValueError),
        ):
            Minute({"source": "other", "full": True}).restore(DEFAULT_MODEL.parent)
        np.testing.assert_allclose(
            combine(np.zeros(3), np.ones(3), np.array([-1, 0, 1])), [0.3, 0.2, 0.1]
        )


@unittest.skipUnless(
    DEFAULT_MODEL.with_name("task3_minute.pt").is_file()
    and DEFAULT_MODEL.with_name("task3_marginal.pt").is_file(),
    "Train the two local V9 models for this end-to-end check",
)
class IsolatedRunner(unittest.TestCase):
    def test_single_overlap_unrelated_permutation_and_missing(self):
        rng = np.random.default_rng(44)
        change = np.r_[True, np.isin(np.arange(7199) % 11, [1, 3, 5, 7, 10])]
        full = rng.integers(110, 161, size=change.sum())[np.cumsum(change) - 1].astype(
            np.float32
        )
        early, late = full[:4800], full[2400:]
        np.testing.assert_array_equal(phase(np.stack([early, late])), [-1.0, 1.0])
        unrelated = rng.integers(120, 150, size=4800).astype(np.float32)
        with (
            patch("task3.context8.match", side_effect=AssertionError),
            patch("task3.label_process.ordered_pairs", side_effect=AssertionError),
            patch("task3.minute9.ordered_pairs", side_effect=AssertionError),
            patch("task3.normal9.ordered_pairs", side_effect=AssertionError),
        ):
            model = RiskModel(DEFAULT_MODEL.with_name("task3_minute.pt"))
            single = [model.run(x) for x in (early, late)]
            for batch, idx in (
                ([early, late], [0, 1]),
                ([late, unrelated, early], [2, 0]),
            ):
                pred = model.predict(batch)
                for one, k in zip(single, idx, strict=True):
                    self.assertEqual(one["risk_class"], pred[k]["risk_class"])
                    self.assertAlmostEqual(
                        one["risk_probability"], pred[k]["risk_probability"], delta=1e-5
                    )
            self.assertAlmostEqual(
                model.run(np.zeros_like(early))["risk_probability"], model.prior
            )


if __name__ == "__main__":
    unittest.main()
