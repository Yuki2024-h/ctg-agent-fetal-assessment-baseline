import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from task3.audit8 import coverage_curve, difference
from task3.bridge8 import policies
from task3.context8 import chronological, match, pairs
from task3.continuous8 import join
from task3.deep_maps import WIDTH
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.horizon8 import Horizon
from task3.kernel8 import kernel
from task3.rank_experiment import digest
from task3.refine import RESULTS, read, weights
from task3.stack8 import aligned
from task3.study8 import SOURCES, repeat
from task3.tangent8 import landmarks
from task3.verify8 import ARCHIVE


class ContextStudy(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(487)
        a, b, c, d, e, f = self.rng.integers(125, 160, size=(6, 2400)).astype(
            np.float32
        )
        self.w = np.stack([np.r_[a, b], np.r_[b, c], np.r_[d, e], np.r_[e, f]])

    def test_match_is_directional_and_uses_no_labels(self):
        idx = np.array([3, 0, 2, 1])
        observed = SimpleNamespace(waves=self.w, groups=np.array([9, 9, 6, 6]))
        p = pairs(observed, idx)
        self.assertEqual(set(map(tuple, p)), {(0, 1), (2, 3)})
        loc = aligned(idx, p)
        np.testing.assert_array_equal(idx[loc], p)
        np.testing.assert_array_equal(
            repeat(np.array([0.1, 0.8]), loc)[loc], [[0.1, 0.1], [0.8, 0.8]]
        )
        with self.assertRaises(ValueError):
            pairs(observed, idx[:3])
        with self.assertRaises(ValueError):
            aligned(idx, np.array([[0, 1], [1, 3]]))
        with self.assertRaises(ValueError):
            aligned(np.array([1, 1]), np.array([[1, 1]]))
        observed.groups[0] = 1
        with self.assertRaises(ValueError):
            pairs(observed, idx)

    def test_no_match_for_chain_collision_or_low_support(self):
        w = self.w
        for batch in (
            w[[0, 1, 1]],
            w[[0]],
            np.zeros_like(w),
            np.ones_like(w) * 135,
            np.stack([w[0], w[1], np.r_[w[1, 2400:], w[2, :2400]]]),
        ):
            self.assertEqual(match(batch).shape, (0, 2))
        bad = w[:2].copy()
        bad[0, 2401] = 0
        bad[1, 1] = -1
        self.assertEqual(match(bad).shape, (0, 2))
        with self.assertRaises(ValueError):
            join(bad)
        with self.assertRaises(ValueError):
            match(w[:, :4500])

    def test_overlap_counted_once(self):
        w = self.w
        raw = join(w)
        self.assertEqual(raw.shape, (2, 7200))
        np.testing.assert_array_equal(raw[:, :4800], w[::2])
        np.testing.assert_array_equal(raw[:, 2400:], w[1::2])
        maps = np.ones((2, WIDTH, 60), np.float32)
        maps[0, :, 30:] = 2
        maps[1, :, :30] = 4
        maps[1, :, 30:] = 5
        x = chronological(maps, np.zeros((2, 339)), "fusion", "unique")
        np.testing.assert_array_equal(x[0, 678:681], [1, 3, 5])

    def test_missing_evidence_alters_only_the_training_target(self):
        h = np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
        targets = dict(policies(np.ones(2), h))
        self.assertLess(targets["visible"][0, 0], targets["visible"][0, 1])
        self.assertLess(targets["visible"][1, 1], targets["visible"][1, 0])
        np.testing.assert_equal(targets["teacher"][0, 0], targets["teacher"][0, 1])
        for t in targets.values():
            self.assertTrue(np.all((0 <= t) & (t <= 1)))

    def test_partial_coverage_counts_ties_and_cross_model_pairs(self):
        y = np.array([1, 1, 0, 0])
        s = np.array([0.4, 0.4, 0.4, 0.4])
        t = np.array([0.9, 0.9, 0.1, 0.1])
        result = coverage_curve(y, s, t, 0.875)
        self.assertEqual(result["expected_auc"]["0"], 0.5)
        self.assertEqual(result["expected_auc"]["0.5"], 0.875)
        self.assertEqual(result["expected_auc"]["1"], 1.0)
        self.assertEqual(result["first_fraction_on_1bp_grid"], 0.5)

    def test_kernel_rows_are_independent(self):
        x = self.rng.normal(size=(12, 24)).astype(np.float32)
        v = landmarks(x, 6)
        np.testing.assert_array_equal(v, landmarks(x, 6))
        for mode in ("dot", "matern", "ntk"):
            z = kernel(x, v, mode)
            np.testing.assert_allclose(z[4:5], kernel(x[4:5], v, mode), atol=1e-6)
            self.assertTrue(np.isfinite(z).all())

    def test_dependent_checkpoints_and_replay(self):
        state = weights(RESULTS / "horizon_eval.pt")
        state["source"] = "different"
        with self.assertRaises(ValueError):
            Horizon(state).restore(RESULTS)
        with self.assertRaises(ValueError):
            difference(np.array([0.4999999]), np.array([0.5000001]))
        with np.load(ARCHIVE, allow_pickle=False) as archive:
            self.assertEqual(
                set(archive.files),
                {
                    f"{name}_{part}"
                    for names in SOURCES.values()
                    for name in names
                    for part in ("mu", "sd", "b")
                },
            )
            for key in archive.files:
                self.assertEqual(archive[key].ndim, 1)

    def test_single_runner_never_pairs_even_exact_overlaps(self):
        with patch(
            "task3.context8.match", side_effect=AssertionError("Other record accessed")
        ):
            for name in ("tangent", "transition", "horizon"):
                model = RiskModel(DEFAULT_MODEL.with_name(f"task3_{name}.pt"))
                single = model.run(self.w[0])["risk_probability"]
                batch = model.predict(self.w[[1, 0, 2]])[1]["risk_probability"]
                self.assertAlmostEqual(single, batch, places=5)
                self.assertEqual(
                    model.run(np.zeros(4800))["risk_probability"], model.prior
                )

    def test_release_hashes_and_boundaries(self):
        report = read(RESULTS / "context8.json")
        self.assertEqual(report["archive"], digest(ARCHIVE))
        for name, models in report["models"].items():
            self.assertEqual(models["eval"], digest(RESULTS / f"{name}_eval.pt"))
            self.assertEqual(
                models["full"], digest(DEFAULT_MODEL.with_name(f"task3_{name}.pt"))
            )
            self.assertEqual(report["replays"][name]["changed_decisions"], 0)
        self.assertEqual(
            report["paired_groups"]["holdout"] * 2, report["n"]["all"]["windows"]
        )
        scores = report["holdout"]
        self.assertAlmostEqual(
            report["targets"]["5"], 1.05 * scores["public"]["all"]["auroc"]
        )
        self.assertNotIn("pair_stack", report["models"])


if __name__ == "__main__":
    unittest.main()
