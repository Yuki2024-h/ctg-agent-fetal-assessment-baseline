import unittest

import numpy as np

from task3.domain7 import Predictor, center, describe, train


class DomainTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(55)

    def test_descriptor_is_record_local_and_ignores_tokens(self):
        m = self.rng.normal(size=(4, 284, 60)).astype(np.float16)
        a = describe(m)
        self.assertEqual(a.shape, (4, 1536))
        np.testing.assert_allclose(a[1], describe(m[1:2])[0])
        m[:, :28] = np.nan
        np.testing.assert_array_equal(a, describe(m))

    def test_domain_alignment_and_deployment(self):
        x = self.rng.normal(size=(20, 284, 60)).astype(np.float16)
        y = np.tile([0, 1], 10)
        a = np.tile([-1.0, -1.0, 1.0, 1.0], 5).astype(np.float32)
        x[:, 28:] += y[:, None, None] * 0.1
        raw = describe(x)
        source = raw[:10]
        state = train(raw, y, a, source, y[:10])
        net = Predictor(state)
        score = net.logits(x, None, a)
        self.assertEqual(net.beta.size, 2 * raw.shape[1] + 2)
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(score[y == 1].mean(), score[y == 0].mean())
        np.testing.assert_allclose(
            score[0], net.logits(x[:1], None, a[:1])[0], atol=1e-5
        )
        ctrl = train(raw, y, a, raw[:0], y[:0])
        self.assertFalse(np.allclose(ctrl["beta"].numpy(), net.beta))
        np.testing.assert_array_equal(ctrl["center"].numpy(), state["center"].numpy())
        with self.assertRaises(ValueError):
            Predictor({**state, "encoders": []})

    def test_constant_channels(self):
        m, s = center(np.ones((3, 4), np.float32))
        np.testing.assert_equal(m, 1)
        np.testing.assert_equal(s, 1)


if __name__ == "__main__":
    unittest.main()
