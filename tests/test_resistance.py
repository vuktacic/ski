import unittest
from skier.plane import Plane
from skier.resistance import longitudinal


class ResistanceTest(unittest.TestCase):
    def test_flat_braking(self):
        r = longitudinal([[12, 0], [10, 0]], [0, 0], 1, 0.4, Plane(glide=0, cda=0))
        self.assertAlmostEqual(r["residual"], 2)
        self.assertAlmostEqual(r["combined"] ** 2, 0.4**2 + (2 / 9.81) ** 2)

    def test_constant_speed_turn(self):
        r = longitudinal([[10, 0], [0, 10]], [0, 0], 1, -0.7)
        self.assertEqual(r["total"], 0)
        self.assertLess(r["residual"], 0)
        self.assertAlmostEqual(r["combined"], 0.7)

    def test_steady_descent(self):
        r = longitudinal([[10, 0], [10, 0]], [-0.25, 0], 1, 0)
        self.assertAlmostEqual(r["total"] / r["normal"], 0.25)
        self.assertAlmostEqual(r["drag"], 0.5 * 1.1 * 0.4375 * 106.25 / 70)
        self.assertAlmostEqual(r["glide"], 0.04 * r["normal"])
