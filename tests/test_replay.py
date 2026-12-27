from importlib.util import find_spec
from math import hypot
import unittest
from skier.replay import simulate


@unittest.skipUnless(find_spec("mujoco"), "Install mujoco for simulation tests")
class ReplayTest(unittest.TestCase):
    def test_grip_comparison(self):
        strong, weak = simulate(1), simulate(0.6)
        for run in strong, weak:
            self.assertEqual(run[50][1], 0)
            self.assertTrue(all(0 <= f[7] <= 1 for f in run))
            self.assertAlmostEqual(hypot(*run[525][3:5]), 11, delta=0.1)
            self.assertEqual(run[-1][3:5], [0, 0])
            self.assertTrue(run[150][4] < 0 < run[250][4])
        self.assertGreater(weak[-1][1], strong[-1][1])
