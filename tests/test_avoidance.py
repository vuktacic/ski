import unittest

import numpy as np

from skier.avoidance import Planner
from skier.plane import Plane
from terrain.surface import Terrain


class Avoidance(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((100, 100), dtype=np.uint8)
        self.ground = Terrain(np.zeros_like(self.mask, dtype=float), 0, 100)

    def action(self):
        return Planner(self.ground, self.mask)(20, 50, 12, 0, 12, Plane(grip=1))

    def test_clear_slope(self):
        self.assertEqual(self.action(), (0.0, 0.0))

    def test_steer_away_from_blocked_and_unknown(self):
        self.mask[:50, 45:] = 2
        self.assertLess(self.action()[0], 0)
        self.mask.fill(1)
        self.mask[50:, 45:] = 3
        self.assertGreater(self.action()[0], 0)

    def test_braking(self):
        self.mask[:, 35:] = 2
        k, b = self.action()
        self.assertGreater(b, 0)
        self.assertLessEqual(b, 1)
        self.assertLessEqual(abs(k), 0.14)

    def test_grid_shape(self):
        with self.assertRaises(ValueError):
            Planner(self.ground, self.mask[:20])
