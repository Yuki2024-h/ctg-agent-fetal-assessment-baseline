"""Regression checks for label-free inference and threshold-independent selection."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import logit

from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.rank_direct import DIRECT, direct_state
from task3.rank_experiment import digest
from task3.rank_policy import ordering, pairwise, predict, select
from task3.rank_scores import NEW, OLD, SHIFTED
from task3.refine import RESULTS, read, weights
from task3.trigger import triggered
from task3.verify_rank import average_precision


class RankingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_soft_troughs_are_local_and_ignore_unsupported_samples(self):
        data = np.zeros((2, 28, 240), np.float32)
        data[0, -1] = 1.0
        data[:, 0, 58:63] = -1.0
        x = triggered(data)
        self.assertEqual(x.shape, (2, 288))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[0], triggered(data[:1])[0])
        self.assertTrue(np.any(x[0] != 0))
        self.assertTrue(np.all(x[1] == 0))

    def test_metrics_are_invariant_to_a_global_logit_shift(self):
        y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        z = np.array([0.9, 0.6, 0.6, 0.5, 0.4, 0.3, 0.1, -1, -2, -3])
        low = np.arange(10) < 6
        self.assertEqual(ordering(y, z, low), ordering(y, z + 0.6, low))
        self.assertAlmostEqual(average_precision(y[:4], z[:4]), (1 + 2 / 3) / 2)
        self.assertAlmostEqual(average_precision(y, z * 0), 0.5)

    def test_grouped_folds_exclude_both_views(self):
        groups = np.repeat(np.arange(30), 2)
        y = groups % 2
        phase = np.tile([-1.0, 1.0], 30)
        scores = {k: groups for k in (*OLD, *NEW, *(n + "_avg" for n in SHIFTED))}
        low = groups % 3 != 0
        seen = []

        def fit(x, labels, alignment):
            self.assertTrue(np.all(np.unique(x[:, 0], return_counts=True)[1] == 2))
            seen.extend(set(groups) - set(x[:, 0]))
            return np.r_[1.0, np.zeros(x.shape[1])], np.zeros(2)

        with (
            patch("task3.rank_policy.ROUTES", {"focus": ((), False, "logistic")}),
            patch("task3.rank_policy.candidate", side_effect=fit),
        ):
            choice, _, _ = select(scores, y, phase, groups, low)
        self.assertEqual(choice, "focus")
        self.assertCountEqual(seen, range(30))

    def test_pairwise_fit_learns_opposite_phase_effects(self):
        a = np.tile([-1.0, 1.0, -1.0, 1.0], 40)
        x = np.tile([-1.0, -1.0, 1.0, 1.0], 40).reshape(-1, 1)
        y = (a * x[:, 0] > 0).astype(int)
        base, delta = pairwise(x, y, a, True)
        recipe = {"blend": base, "phase_blend": delta, "correction": [0.0, 0.0]}
        z = predict(x, a, recipe)
        self.assertGreater(z[y == 1].min(), z[y == 0].max())
        np.testing.assert_allclose(predict(x, a * 0, recipe), x @ base[:-1] + base[-1])

    def test_frozen_release_and_replay(self):
        r = read(RESULTS / "rank.json")
        self.assertEqual(r["operating_points"], read(RESULTS / "quiet.json")["operating_points"])
        self.assertTrue(r["promote"])
        for name, path in (
            ("eval", RESULTS / "rank_eval.pt"),
            ("full", DEFAULT_MODEL.with_name("task3_rank.pt")),
            ("study", RESULTS / "rank_study.pt"),
        ):
            self.assertEqual(digest(path), r["models"][name])
        archive = weights(RESULTS / "rank_study.pt")
        for tag in ("dev", "full"):
            self.assertEqual(set(archive[tag]), set(NEW))
        model = RiskModel(DEFAULT_MODEL.with_name("task3_rank.pt"))
        x = np.random.default_rng(97).normal(130, 6, (2, 4800)).astype(np.float32)
        x[1] = np.nan
        out = model.predict(x)
        self.assertEqual(out[1]["risk_probability"], model.prior)
        p = model.run(x[0])["risk_probability"]
        self.assertAlmostEqual(p, out[0]["risk_probability"], places=5)
        neutral = RiskModel(
            DEFAULT_MODEL.with_name("task3_rank.pt"), operating_point="neutral"
        ).run(x[0])["risk_probability"]
        self.assertAlmostEqual(logit(p) - logit(neutral), 0.2, places=5)
        with self.assertRaises(ValueError):
            RiskModel(operating_point="adaptive")

    def test_direct_view_freezes_networks_and_removes_only_token_shifts(self):
        state = weights(RESULTS / "rank_eval.pt")
        recipe = read(DIRECT)["recipe"]
        simple = direct_state(state, recipe)
        self.assertIs(simple["models"], state["models"])
        self.assertEqual(simple["shift"], state["shift"])
        for name in SHIFTED:
            self.assertEqual(state["extension"]["experts"][name]["radius"], 2)
            self.assertEqual(simple["extension"]["experts"][name]["radius"], 0)
        model = RiskModel(direct=True)
        x = np.random.default_rng(485).uniform(118, 158, (2, 4800))
        self.assertAlmostEqual(
            model.run(x[0])["risk_probability"], model.predict(x)[0]["risk_probability"], places=5
        )
        with self.assertRaises(ValueError):
            RiskModel(RESULTS / "focus_eval.pt", direct=True)
