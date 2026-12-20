import unittest

import numpy as np
import torch

from ctg_baseline.tools import fill_fhr
from task3.cross_rank import Encoders
from task3.deep_context import objective
from task3.deep_ensemble import NEW, Heads, legacy
from task3.deep_maps import LAYERS, WIDTH, Readout, compress
from task3.deep_oof import folds
from task3.deep_privileged import gram, student, teacher_predictions
from task3.deep_sequence import bases
from task3.deep_sequence import compress as reduce_maps
from task3.deep_views import perturb
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.fusion import segment, standardized
from task3.rank_experiment import digest
from task3.refine import RESULTS, read, weights


class DeepChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(39)
        self.x = self.rng.normal(141, 5, (3, 4800)).astype(np.float32)
        self.x[1, :] = 0
        self.x[0, 250:300] = np.nan

    @torch.inference_mode()
    def test_maps_retain_the_public_predictions(self):
        model = Readout()
        maps, p, native = model.forward(self.x)
        self.assertEqual(len(LAYERS), 19)
        self.assertEqual(maps.shape, (3, WIDTH, 60))
        filled = np.stack([fill_fhr(w)[0] for w in self.x])
        original = segment(model.unet, filled)
        torch.testing.assert_close(p, original)
        z = model.risk[0](torch.from_numpy(standardized(filled)[:, None]), original)
        np.testing.assert_allclose(native, z.flatten().numpy(), atol=1e-6)
        expected = Encoders("cpu").maps(self.x, np.zeros((3, 28, 240))).numpy()
        np.testing.assert_array_equal(legacy(maps), expected)
        with self.assertRaises(ValueError):
            compress(torch.randn(2, 3, 61))

    def test_oof_partition_has_no_repeated_groups(self):
        groups = np.repeat(np.arange(23), 2)
        held_out = []
        for train, valid in folds(groups):
            self.assertEqual(len(np.intersect1d(groups[train], groups[valid])), 0)
            held_out.extend(valid)
        np.testing.assert_array_equal(sorted(held_out), np.arange(len(groups)))

    def test_kernel_excludes_the_target_group(self):
        x = self.rng.normal(size=(14, 6)).astype(np.float32)
        y = self.rng.normal(size=10).astype(np.float32)
        k = gram(x, 10)
        a, b = teacher_predictions(k, y, 0.3)
        np.testing.assert_allclose(student(k, y, 0.3), b, atol=1e-5)
        for i in range(len(y)):
            mask = np.arange(len(y)) != i
            part = k[: len(y)][mask][:, mask]
            ref = k[i, mask] @ np.linalg.solve(part + 0.3 * np.eye(len(part)), y[mask])
            self.assertAlmostEqual(float(a[i]), float(ref), places=5)
        x[-1] += 20
        np.testing.assert_allclose(gram(x, 10)[:-1], k[:-1], atol=1e-6)

    def test_context_gradient_and_map_independence(self):
        h = self.rng.normal(size=(20, 7)).astype(np.float32)
        y = self.rng.integers(2, size=10)
        b = self.rng.normal(size=7)
        _, g = objective(b, h, y, 0.4)
        for i, step in enumerate(0.001 * np.eye(7)):
            slope = (
                objective(b + step, h, y, 0.4)[0] - objective(b - step, h, y, 0.4)[0]
            ) / 0.002
            self.assertAlmostEqual(float(g[i]), float(slope), places=3)
        x = self.rng.normal(size=(6, WIDTH, 60)).astype(np.float16)
        axes = bases(x[:3])
        np.testing.assert_allclose(
            reduce_maps(x, axes)[3:4], reduce_maps(x[3:4], axes), atol=0.002
        )
        for mode in ("jitter", "gain", "offset"):
            np.testing.assert_allclose(
                perturb(self.x, mode, -1)[0], perturb(self.x[:1], mode, -1)[0]
            )

    def test_released_artifacts_and_inference_isolation(self):
        for key in ("joint", "deep"):
            report = read(RESULTS / f"{key}.json")
            model = DEFAULT_MODEL.with_name(f"task3_{key}.pt")
            self.assertEqual(report["models"]["full"], digest(model))
            self.assertEqual(
                report["models"]["eval"], digest(RESULTS / f"{key}_eval.pt")
            )
            self.assertEqual(report["replay"]["windows"], 5260)
            self.assertEqual(report["replay"]["class_disagreements"], 0)
            self.assertLess(report["replay"]["max_abs_error"], 1e-5)
            net = RiskModel(model)
            scores = net.predict(self.x)
            self.assertEqual(scores[1]["risk_probability"], net.prior)
            one = net.run(self.x[0])
            self.assertAlmostEqual(
                scores[0]["risk_probability"], one["risk_probability"], places=5
            )
            permuted = net.predict(self.x[::-1])
            self.assertAlmostEqual(
                scores[2]["risk_probability"], permuted[0]["risk_probability"], places=5
            )

    def test_expert_archive_and_provenance(self):
        report = read(RESULTS / "deep.json")
        path = RESULTS / "deep_study.pt"
        self.assertEqual(digest(path), report["models"]["study"])
        archive = weights(path)
        for stage in ("dev", "full"):
            states = archive[stage]
            self.assertEqual(set(states), set(NEW) | {"pool"})
            Heads(states)
        bad = dict(archive["dev"]["joint"], encoders=["changed"])
        with self.assertRaises(ValueError):
            Heads({"joint": bad})


if __name__ == "__main__":
    unittest.main()
