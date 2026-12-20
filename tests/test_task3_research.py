"""Synthetic isolation checks and published artifact compatibility."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from task3.distill import paired_targets
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.noise import anchors, forward_logits
from task3.refine import RESULTS, package, read, weights
from task3.trajectory import trends
from task3.verify_refinement import probabilities
from task3.wave_ssl import WaveNet, waveform


class ResearchTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.x = np.random.default_rng(9).uniform(120, 160, (4, 4800)).astype(np.float32)

    def test_pretrain_local_targets_and_gaps(self):
        self.x[0] = np.nan
        self.x[1] = 0
        before = waveform(self.x)
        self.assertEqual(before.shape, (4, 13, 120))
        self.assertTrue(np.all(before[:2] == 0))
        self.x[3, :40] = 133
        np.testing.assert_array_equal(before[:, :, 1:], waveform(self.x)[:, :, 1:])
        net = WaveNet()
        loss = net.reconstruct(torch.from_numpy(before))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(next(net.encoder.parameters()).grad)
        self.assertEqual(float(net.reconstruct(torch.zeros(3, 13, 120)).detach()), 0)

    def test_teacher_excludes_entire_target_pair(self):
        group = np.repeat(np.arange(8), 2)
        a = np.tile([1, -1], 8)
        y = group % 2
        x = group[:, None].astype(float)
        w = np.repeat(x, 4800, axis=1)
        seen = []

        def predict(teacher, features):
            held = set(features[:, 0])
            self.assertFalse(teacher & held)
            seen.extend(held)
            return np.zeros(len(features))

        args = x, y, group, a, w, np.arange(len(w))
        with (
            patch("task3.distill.fit_trees", side_effect=lambda x, *args, **kw: set(x[:, 0])),
            patch("task3.distill.predict_trees", side_effect=predict),
        ):
            soft, _ = paired_targets(*args)
        self.assertCountEqual(seen, range(8))
        np.testing.assert_allclose(soft, 0.65 * y + 0.175)
        w[0, 0] = 111
        with self.assertRaises(ValueError):
            paired_targets(*args)

    def test_noise_map_is_bounded_and_monotone(self):
        _, rates = anchors(np.tile([1, 0], 20), np.arange(40), np.repeat([-1, 1], 20))
        self.assertTrue(np.all((rates >= 0) & (rates <= 0.12)))
        m = torch.linspace(-4, 4, 21, requires_grad=True)
        r = torch.as_tensor(rates, dtype=torch.float32)
        for a in (-1, 0, 1):
            z = forward_logits(m, torch.full_like(m, a), r)
            self.assertTrue(torch.all(z.diff() > 0))
            z.sum().backward()
        assert m.grad is not None
        self.assertTrue(torch.isfinite(m.grad).all())

    def test_trajectory_does_not_mix_windows(self):
        t = np.zeros((3, 28, 240))
        t[0, :, 120:] = 1
        t[2] = 2
        f = trends(t)
        self.assertEqual(f.shape, (3, 672))
        np.testing.assert_array_equal(f[0], trends(t[:1])[0])
        self.assertFalse(np.allclose(f[0], trends(t[:1, :, ::-1])[0]))

    def test_models_and_archive(self):
        r = read(RESULTS / "refinement.json")
        combined = DEFAULT_MODEL.with_name("task3_combined.pt")
        digests = read(RESULTS / "replay.json")["checkpoint_sha256"]
        for name in ("combined", "refined"):
            for part, where in (
                ("full", DEFAULT_MODEL.with_name(f"task3_{name}.pt")),
                ("eval", RESULTS / f"{name}_eval.pt"),
            ):
                self.assertEqual(
                    hashlib.sha256(where.read_bytes()).hexdigest(), digests[f"{name}_{part}"]
                )
        bundle = RESULTS / "ablation.pt"
        self.assertEqual(
            hashlib.sha256(bundle.read_bytes()).hexdigest(), r["checkpoint_sha256"]["ablation"]
        )
        state = weights(bundle)
        self.assertEqual(set(state["dev"]), {"trajectory", "distill", "noise", "ssl"})
        base = weights(RESULTS / "hybrid_eval.pt")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trial.pt"
            for name, recipe in r["secondary_recipes"].items():
                torch.save(package(base, state["dev"], recipe), path)
                model = RiskModel(path)
                p = model.predict(self.x)
                one = model.run(self.x[0])
                self.assertAlmostEqual(p[0]["risk_probability"], one["risk_probability"], places=5)
                if name == "all":
                    self.assertEqual(p, RiskModel(RESULTS / "combined_eval.pt").predict(self.x))
        native = RiskModel(combined)
        for x in (np.full(4800, np.nan), np.zeros(4800)):
            self.assertEqual(native.run(x)["risk_probability"], native.prior)

    def test_replay_rejects_misalignment_or_wrong_class(self):
        with TemporaryDirectory() as folder:
            fp = Path(folder) / "output.jsonl"
            record = {"record_id": "id", "risk_probability": 0.5, "risk_class": 1}
            fp.write_text(json.dumps(record))
            self.assertEqual(probabilities(fp, ["id"])[0], 0.5)
            with self.assertRaises(ValueError):
                probabilities(fp, ["other"])
            record["risk_class"] = 0
            fp.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                probabilities(fp, ["id"])
