import unittest
import numpy as np
from skier.quantiles import fit


class QuantileTest(unittest.TestCase):
    def test_known_percentiles(self):
        # At each of three distinct loads, 9 ordered responses. Unique
        # 10th, 50th and 90th percentile fits use ranks 1, 5, and 9.
        X = np.repeat([[9.0, 1.0], [9.5, 2.0], [9.7, 3.0]], 9, axis=0)
        y = X @ [0.02, 0.5] + X[:, 0] * np.tile(np.arange(9) * 0.01, 3)
        for q, mu in [(0.1, 0.02), (0.5, 0.06), (0.9, 0.1)]:
            np.testing.assert_allclose(fit(X, y, q), [mu, 0.5])

    def test_unidentifiable(self):
        with self.assertRaises(ValueError):
            fit(np.ones((5, 2)), np.ones(5), 0.1)
