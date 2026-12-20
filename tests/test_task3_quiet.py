"""Isolation, calibration, and deployment checks for low-variability experiments."""

import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import expit, logit

from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.latent import context_targets
from task3.mil import bag_loss
from task3.quiet_experiment import pack
from task3.quiet_policy import ROUTES, apply_route, fit_recipe
from task3.refine import RESULTS, matrix, read, weights
from task3.specialist import marginal, micro, pair_regime
from task3.verify_quiet import true_at_budget


class QuietTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_micro_features_tolerate_gaps_and_are_local(self):
        waves = np.full((3, 4800), 135.0)
        waves[0, 300:450] -= 4
        waves[1] = np.nan
        waves[2, ::2] = 0
        x = micro(waves)
        self.assertEqual(x.shape, (3, 156))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[0], micro(waves[:1])[0])
        self.assertGreater(x[0, 1:].max(), 0)

    def test_hidden_regime_is_marginalized(self):
        z = np.log([[0.11, 0.13, 0.17, 0.59], [0.23, 0.21, 0.32, 0.24]])
        np.testing.assert_allclose(expit(marginal(z)), [0.72, 0.45])
        group = np.array([2, 1, 1, 2])
        phase = np.array([1, -1, 1, -1])
        low = np.array([True, False, True, False])
        np.testing.assert_array_equal(pair_regime(group, phase, low), ~low)
        with self.assertRaises(ValueError):
            pair_regime(group[:-1], phase[:-1], low[:-1])

    def test_context_targets_use_only_nonoverlapping_halves(self):
        data = SimpleNamespace(
            groups=np.zeros(2),
            y=np.ones(2),
            phase=np.array([-1, 1]),
            waves=np.full((2, 4800), 132.0),
            tokens=np.zeros((2, 28, 240)),
        )
        data.tokens[0, :, :120] = -2
        data.tokens[1, :, 120:] = 3
        order = np.array([1, 0])
        result = context_targets(data, order)
        np.testing.assert_array_equal(result[:, :12], np.repeat([[-1], [1]], 12, axis=1))
        data.tokens[0, :, 120:] = 99
        data.tokens[1, :, :120] = -77
        np.testing.assert_array_equal(result, context_targets(data, order))
        data.waves[0, -1] += 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            context_targets(data, order)

    def test_mil_loss_has_gradients_with_and_without_pairs(self):
        for mask in ([True, True], [False, False], [False, True], [True, False]):
            z = torch.tensor([0.4, -0.6], requires_grad=True)
            loss = bag_loss(z, torch.tensor([0.0, 1.0]), torch.tensor(mask))
            loss.backward()
            assert z.grad is not None
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertGreater(float(z.grad[0]), 0.0)
            self.assertLess(float(z.grad[1]), 0.0)

    def test_two_specialists_preserve_global_intercept_and_local_blend(self):
        key = "paired_specialist"
        shared, local = ROUTES[key]
        scores = {name: np.ones(4) for name in local}
        a = np.zeros(4)
        quiet = np.array([True, False, False, True])

        def fit(x, y, phase):
            return np.r_[np.ones(x.shape[1]), 0.35], np.zeros(2)

        with patch("task3.quiet_policy.candidate", side_effect=fit):
            recipe = fit_recipe(scores, np.arange(4) % 2, a, quiet, key)
        self.assertEqual(recipe["blend"][-3:], [0.0, 0.0, 0.35])
        state = pack(
            {"branches": shared, "extension": {}},
            {name: {} for name in local},
            recipe,
            {"balanced": 0.0},
            7.5,
        )
        self.assertEqual(state["branches"], list(local))
        x = matrix(scores, state["branches"])
        np.testing.assert_allclose(apply_route(x, a, quiet, state), len(shared) + 0.35 + quiet)

    def test_fixed_alert_count_splits_ties(self):
        y = np.array([1, 0, 1, 0])
        p = np.array([0.8, 0.5, 0.5, 0.2])
        self.assertEqual(true_at_budget(y, p, 0), 0)
        self.assertEqual(true_at_budget(y, p, 2), 1.5)
        self.assertEqual(true_at_budget(y, p, 4), 2)

    def test_released_models_and_single_window_inference(self):
        report = read(RESULTS / "quiet.json")
        focus = DEFAULT_MODEL.with_name("task3_focus.pt")
        for name, path in (
            ("eval", RESULTS / "focus_eval.pt"),
            ("full", focus),
            ("study", RESULTS / "quiet_study.pt"),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), report["models"][name])
        study = weights(RESULTS / "quiet_study.pt")
        for part in ("eval", "full"):
            self.assertEqual(set(study[part]), set(report["single_holdout"]))
        x = np.random.default_rng(61).normal(132, 3, (2, 4800))
        x[1] = np.nan
        default = RiskModel(focus)
        result = default.predict(x)
        self.assertEqual(result[1]["risk_probability"], default.prior)
        p = result[0]["risk_probability"]
        shifts = report["operating_points"]
        for name, shift in shifts.items():
            model = RiskModel(focus, operating_point=name)
            q = model.run(x[0])["risk_probability"]
            self.assertAlmostEqual(logit(q) - logit(p), shift - shifts["balanced"], places=5)
        with self.assertRaises(ValueError):
            RiskModel(DEFAULT_MODEL.with_name("task3_combined.pt"), operating_point="recall")
        with self.assertRaises(ValueError):
            RiskModel(operating_point="invalid")
