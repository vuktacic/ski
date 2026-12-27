import unittest
import numpy as np
from skier.demand import demand, gradient


class LateralDemand(unittest.TestCase):
    def test_plane_and_hole(self):
        row, col = np.indices((9, 9))
        z = 0.1 * col - 0.2 * row
        np.testing.assert_allclose(gradient(z, 4, 4, 3), [0.1, 0.2])
        z[3, 2] = np.nan
        self.assertIsNone(gradient(z, 4, 4, 3))
        self.assertIsNone(gradient(z, 0, 0, 3))

    def test_traverse(self):
        # East-facing skier, north is uphill. Edge counteracts downhill gravity.
        a, g, q = demand([[10, 0], [10, 0]], [0, 0.4], 1)
        self.assertAlmostEqual(a, 0)
        self.assertLess(g, 0)
        self.assertAlmostEqual(q, 0.4)

    def test_flat_left(self):
        a, g, q = demand([[10, -1], [10, 1]], [0, 0], 1)
        self.assertAlmostEqual(a, 2)
        self.assertAlmostEqual(g, 0)
        self.assertAlmostEqual(q, 2 / 9.81)

    def test_fall_line(self):
        self.assertAlmostEqual(demand([[10, 0], [12, 0]], [-0.4, 0], 1)[2], 0)
