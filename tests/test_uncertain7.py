import unittest

import numpy as np
from scipy.special import expit

from task3.uncertain7 import descriptors, disagreement, marginal, optimize


class UncertaintyTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(910)

    def test_disagreement_crossfit_excludes_the_whole_pair(self):
        x = self.rng.normal(size=(76, 10)).astype(np.float32)
        y = (np.arange(38) % 2).astype(np.float32)
        p = disagreement(x, y)
        y[7] = 1 - y[7]
        q = disagreement(x, y)
        np.testing.assert_array_equal(p[::2], p[1::2])
        np.testing.assert_array_equal(p[14:16], q[14:16])
        self.assertGreater(float(np.mean(abs(p - q))), 0.0)
        with self.assertRaises(ValueError):
            disagreement(x[:-1], y)

    def test_probability_mixture_and_supervised_control(self):
        h = self.rng.normal(size=(12, 7)).astype(np.float32)
        w = self.rng.normal(size=7)
        delta = self.rng.normal(size=7)
        g = self.rng.normal(size=7)
        z = marginal(h, np.r_[w, delta], g)
        self.assertTrue(np.isfinite(z).all())
        expected = expit(h @ g) * expit(h @ (w + delta)) + (1 - expit(h @ g)) * expit(
            h @ (w - delta)
        )
        np.testing.assert_allclose(expit(z), expected)
        np.testing.assert_allclose(marginal(h, w, None), h @ w)
        np.testing.assert_allclose(marginal(h, np.r_[w, w * 0], g), h @ w, atol=1.0e-8)
        np.testing.assert_allclose(marginal(h[:1], np.r_[w, delta], g), z[:1])

    def test_descriptors_do_not_mix_records(self):
        maps = self.rng.normal(size=(3, 284, 60)).astype(np.float16)
        feat = self.rng.normal(size=(3, 339)).astype(np.float32)
        t = descriptors(maps, feat)
        self.assertEqual(t.shape, (3, 1875))
        np.testing.assert_allclose(t[1], descriptors(maps[1:2], feat[1:2])[0])
        self.assertTrue(np.isfinite(t).all())

    def test_conditioned_fit_recovers_opposite_effects(self):
        gate = np.repeat([0.0, 1.0], 40)
        h = np.tile([-1.0, 1.0], 40).astype(np.float32)[:, None]
        y = (h[:, 0] * (2 * gate - 1) > 0).astype(float)
        b = optimize(h, y, 0.025, gate)
        self.assertGreater(b[1], abs(b[0]))
        self.assertAlmostEqual(optimize(h, y, 0.025)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
