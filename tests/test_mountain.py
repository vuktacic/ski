import unittest
import numpy as np

try:
    from skier.mountain import Terrain, simulate, steer, surface, world, Plane, mj
except ImportError as exc:
    raise unittest.SkipTest(str(exc))


class Mountain(unittest.TestCase):
    def test_heightfield_axes(self):
        y, x = np.indices((30, 40))
        ground = Terrain(100.0 + 0.2 * x - 0.3 * y, -20, 15)
        m = world(ground, Plane())
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        for u, v in [(5.0, 4.0), (-10.0, -5.0)]:
            dist = mj.mj_rayHfield(
                m, d, 0, np.array([u, v, 150.0]), np.array([0.0, 0.0, -1.0])
            )
            self.assertAlmostEqual(150 - dist, ground.height(u, v), places=5)

    def test_plane_contact(self):
        z = np.tile(np.linspace(10.0, 0.0, 60), (40, 1))
        f, stats = simulate(
            Terrain(z, 0, 40), [0, 10, 20, 10, 0], duration=1, azimuth=90
        )
        self.assertAlmostEqual(f[-1, 2], 20, places=4)
        self.assertLess(f[-1, 3], f[0, 3])
        self.assertLess(stats["air_s"], 0.05)
        self.assertLess(stats["penetration_m"], 0.01)

    def test_gap(self):
        z = np.ones((40, 40))
        z[3, 4] = np.nan
        with self.assertRaises(ValueError):
            surface(Terrain(z, 0, 40), (5, 5, 35, 35), 1)

    def test_avoidance(self):
        space = np.full((120, 120), 30.0)
        self.assertAlmostEqual(steer(space, 60, 60, 0), 0)
        space[:50, 55:70] = 0
        self.assertLess(steer(space, 60, 60, 0), 0)
