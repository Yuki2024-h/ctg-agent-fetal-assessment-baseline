"""Isolation and signal-support checks for the native sampling experiment."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from task3.cadence import phase
from task3.native_rate import (
    CHANNELS,
    Predictor,
    UpdateNet,
    grid,
    native_tokens,
    profile,
)


def synthetic(code):
    slots = grid(code)
    values = np.where(np.arange(len(slots)) % 2, 145.0, 130.0)
    return np.repeat(values, np.diff(np.r_[slots, 4800])).astype(np.float32)


class NativeRateTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_profile_uses_fit_rows_only(self):
        waves = np.stack([synthetic(-1), np.full(4800, 125.0)])
        data = SimpleNamespace(waves=waves, phase=phase(waves), tr=np.array([0]))
        summary = profile(data)
        self.assertEqual(summary["n"], 1)
        self.assertNotIn("0", summary)
        self.assertEqual(summary["flat_fraction"], {"raw": 2618 / 4799, "native": 0.0})

    def test_update_schedule_suppresses_artificial_flat_steps(self):
        waves = np.stack([synthetic(-1), synthetic(1)])
        np.testing.assert_array_equal(phase(waves), [-1, 1])
        values = native_tokens(waves)
        self.assertEqual(values.shape, (2, CHANNELS, 240))
        self.assertTrue((values[:, 0] == 1).all())
        self.assertTrue((values[:, 1] == 0).all())
        self.assertTrue((values[:, 6] == 1).all())
        self.assertTrue((np.diff(waves, axis=1) == 0).mean() > 0.5)

    def test_real_flat_updates_survive(self):
        wave = synthetic(-1)
        wave[22:121] = 140.0
        self.assertEqual(phase(wave[None])[0], -1)
        self.assertEqual(native_tokens(wave[None])[0, 1, 3], 1)

    def test_gaps_do_not_create_artificial_steps(self):
        x = np.full((2, 4800), np.nan, np.float32)
        x[0, :2000] = 125
        x[0, 2020:] = 155
        views = native_tokens(x)
        self.assertTrue(np.isfinite(views).all())
        self.assertTrue((views[1] == 0).all())
        self.assertTrue((views[0, 2] == 0).all())

    def test_one_window_matches_batch_and_control_ignores_raw_view(self):
        state = {
            "control": False,
            "center": torch.zeros(339),
            "scale": torch.ones(339),
            "net": UpdateNet().state_dict(),
        }
        waves = np.stack([synthetic(-1), synthetic(1), np.full(4800, np.nan)])
        rng = np.random.default_rng(17)
        x = rng.normal(size=(3, 339))
        tokens = rng.normal(size=(3, 28, 240))
        tokens[:, -1] = 1
        a = phase(waves)
        model = Predictor(state)
        z = model.logits(waves, x, tokens, a)
        self.assertTrue(np.isfinite(z).all())
        for i in range(3):
            sl = slice(i, i + 1)
            self.assertAlmostEqual(
                z[i], model.logits(waves[sl], x[sl], tokens[sl], a[sl])[0], places=5
            )
        control = Predictor({**state, "control": True})
        np.testing.assert_array_equal(
            control.logits(waves, x, tokens, a), control.logits(None, x, tokens, a)
        )
