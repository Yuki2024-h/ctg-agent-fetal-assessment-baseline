import unittest

import numpy as np
import torch

from task3.chase_experiment import package
from task3.chase_policy import smooth_auc
from task3.chase_scores import EXPERTS
from task3.cross_rank import LocalRank
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.fusion import context_predictor
from task3.motif_rank import bank, motifs, train_bias
from task3.physiology import physiology
from task3.pulse_rank import paired_loss, signal
from task3.rank_experiment import digest
from task3.refine import RESULTS, read, weights
from task3.residual_rank import crossfit


class RankingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.rng = np.random.default_rng(822)

    def test_band_concordance_matches_every_pair_and_gradient(self):
        z = self.rng.standard_normal(97)
        z[:6] = [0, 0, 0.6, -0.6, 1.2, 0]
        y = np.arange(len(z)) % 2
        for width in (0.6, 1.2, 0.07):
            value, gradient = smooth_auc(z, y, width)
            d = np.clip((z[y == 1, None] - z[None, y == 0]) / width, -1.0, 1.0)
            slope = (0.75 * d**2 - 0.75) / (width * d.size)
            self.assertAlmostEqual(
                value, np.mean(0.5 - 0.75 * d + 0.25 * d**3), places=10
            )
            np.testing.assert_allclose(gradient[y == 1], slope.sum(1), atol=1e-10)
            np.testing.assert_allclose(gradient[y == 0], -slope.sum(0), atol=1e-10)
            self.assertAlmostEqual(float(gradient.sum()), 0.0)
        with self.assertRaises(ValueError):
            smooth_auc(z, y, 0)
        with self.assertRaises(ValueError):
            smooth_auc(z, np.ones_like(y), 1.0)

    def test_sibling_cross_fit_excludes_entire_pair(self):
        x = self.rng.normal(size=(60, 9)).astype(np.float32)
        y = np.arange(30, dtype=np.float32) % 2
        z, delta = crossfit(x, y)
        y[0] = 1 - y[0]
        z2, delta2 = crossfit(x, y)
        np.testing.assert_allclose(z[:2], z2[:2])
        np.testing.assert_allclose(delta[:2], delta2[:2])

    def test_native_windows_are_local_and_missing_safe(self):
        x = self.rng.normal(140, 4, (3, 4800))
        x[1] = np.nan
        x[0, 50:80] = 0
        a = np.array([-1.0, 0.0, 1.0])
        for fn in (physiology, signal):
            t = fn(x, a)
            self.assertTrue(np.isfinite(t).all())
            for i in range(3):
                np.testing.assert_allclose(
                    t[i], fn(x[i : i + 1], a[i : i + 1])[0], atol=1e-6
                )
        self.assertTrue((signal(x, a)[1] == 0).all())

    def test_motif_bank_handles_zero_support_and_independent_windows(self):
        x = self.rng.standard_normal((6, 28, 240)).astype(np.float32)
        x[:, 27] = 1
        filters = bank()
        train_bias(x[:3], filters)
        x[4, 27] = 0
        z = motifs(x, filters)
        np.testing.assert_equal(z[4], 0)
        np.testing.assert_allclose(motifs(x[3:4], filters)[0], z[3])

    def test_local_rank_is_per_record_and_pair_loss_prefers_correct_order(self):
        model = LocalRank().eval()
        x = torch.randn(3, 284, 60)
        a = torch.tensor([-1.0, 0.0, 1.0])
        with torch.inference_mode():
            z = model(x, a)
            torch.testing.assert_close(z[1:2], model(x[1:2], a[1:2]))
        y = torch.tensor([1.0, 0.0, 1.0])
        self.assertLess(paired_loss(y, y, a, y), paired_loss(-y, y, a, y))

    def test_pack_does_not_overwrite_v5_or_shift_new_branches(self):
        base = {
            "branches": ["mil_control"],
            "extension": {"experts": {"mil_control": {"radius": 2}}},
        }
        recipe = {
            "names": ["mil_control", "hard"],
            "average": False,
            "blend": [1.0, 0.0, 0.0],
            "phase_blend": [0.0] * 3,
            "correction": [0.0, 0.0],
        }
        out = package(base, {"hard": {}}, recipe)
        self.assertEqual(out["extension"]["experts"]["mil_control"]["radius"], 0)
        self.assertEqual(base["extension"]["experts"]["mil_control"]["radius"], 2)
        self.assertNotIn("radius", out["extension"]["experts"]["hard"])
        with self.assertRaises(ValueError):
            package(base, {}, dict(recipe, names=["hard", "mil_control"]))

    def test_release_integrity_and_input_isolation(self):
        report = read(RESULTS / "chase.json")
        self.assertTrue(report["promote"])
        self.assertEqual(
            report["operating_points"], read(RESULTS / "rank.json")["operating_points"]
        )
        self.assertEqual(report["replay"]["class_disagreements"], 0)
        self.assertEqual(DEFAULT_MODEL.name, "task3_chase.pt")
        self.assertEqual(report["models"]["eval"], digest(RESULTS / "chase_eval.pt"))
        self.assertEqual(report["models"]["full"], digest(DEFAULT_MODEL))
        archive = RESULTS / "chase_study.pt"
        self.assertEqual(report["models"]["study"], digest(archive))
        study = weights(archive)
        for prefix in ("dev", "full"):
            self.assertEqual(set(study[prefix]), set(EXPERTS))
        for branch in EXPERTS:
            context_predictor(branch, study["dev"][branch])
        for name in ("chase", "pooled"):
            model = RiskModel(DEFAULT_MODEL.with_name(f"task3_{name}.pt"))
            x = self.rng.normal(140, 7, (3, 4800)).astype(np.float32)
            x[1] = np.nan
            scores = model.predict(x)
            self.assertEqual(scores[1]["risk_probability"], model.prior)
            self.assertAlmostEqual(
                model.run(x[0])["risk_probability"],
                scores[0]["risk_probability"],
                places=5,
            )
            self.assertAlmostEqual(
                model.predict(x[::-1])[0]["risk_probability"],
                scores[2]["risk_probability"],
                places=5,
            )

    def test_pooled_disclosure_and_weights(self):
        report = read(RESULTS / "pool.json")
        self.assertFalse(report["promote"])
        self.assertEqual(report["replay"]["windows"], 5260)
        self.assertEqual(report["replay"]["class_disagreements"], 0)
        self.assertEqual(report["models"]["eval"], digest(RESULTS / "pooled_eval.pt"))
        self.assertEqual(
            report["models"]["full"], digest(DEFAULT_MODEL.with_name("task3_pooled.pt"))
        )
        actual = report["holdout"]["all"]
        baseline = read(RESULTS / "chase.json")["holdout"]["public"]["all"]["auroc"]
        self.assertAlmostEqual(
            actual["relative_inversion_reduction_pct"],
            100 * (actual["auroc"] - baseline) / (1 - baseline),
        )
        self.assertAlmostEqual(
            actual["vs_public"]["auroc"]["relative_pct"],
            100 * (actual["auroc"] / baseline - 1),
        )

    def test_all_new_model_keys_are_unique(self):
        self.assertEqual(len(set(EXPERTS)), len(EXPERTS))
        with self.assertRaises(KeyError):
            context_predictor("not_registered", {})


if __name__ == "__main__":
    unittest.main()
