import unittest

import numpy as np

try:
    from skier.skis import Plane, body, simulate, world
    from terrain.surface import Terrain
except ImportError as exc:
    raise unittest.SkipTest(str(exc))


class CoupledSkis(unittest.TestCase):
    def setUp(self):
        self.flat = Terrain(np.zeros((100, 100)), 0, 100)

    def test_rig(self):
        p = Plane()
        m = world(self.flat, p, body(p))
        self.assertAlmostEqual(m.body_mass.sum(), 70)
        self.assertEqual(m.nv, 7)
        self.assertEqual(
            {
                m.geom(side + end).bodyid[0]
                for side in ["left", "right"]
                for end in ["front", "rear"]
            },
            {m.body("pair").id},
        )

    def test_turns_and_stop(self):
        commands = iter([(0.04, 0)] * 10 + [(-0.04, 0)] * 10 + [(0, 0.7)] * 16)
        f, s = simulate(
            self.flat, [0, 20, 50, 11, 0], lambda *args: next(commands), duration=7
        )
        self.assertGreater(f[20, 9], 10)
        self.assertLess(f[60, 9], -10)
        self.assertGreater(f[40, 8], f[80, 8])
        self.assertLess(np.linalg.norm(f[-1, 4:6]), 0.01)
        self.assertLess(np.ptp(f[-20:, 8]), 1)
        self.assertLess(s["penetration_m"], 0.01)
        self.assertEqual(f[-1, 12], 3)
        pads = f[:, 17:].reshape(-1, 4, 2)
        np.testing.assert_allclose(
            np.linalg.norm(pads[:, 0] - pads[:, 2], axis=1), 0.4, atol=0.001
        )

    def test_mirrored_steering(self):
        def turn(k):
            return simulate(
                self.flat, [0, 20, 50, 10, 0], lambda *args: (k, 0), duration=1
            )[0][-1]

        l, r = turn(0.035), turn(-0.035)
        self.assertGreater(l[2], 50)
        self.assertAlmostEqual(l[2] + r[2], 100, delta=0.02)
        self.assertAlmostEqual(l[9], -r[9], delta=0.1)

    def test_dense_output_preserves_original_states(self):
        def run(dense):
            return simulate(
                self.flat,
                [0, 20, 50, 10, 0],
                lambda *args: (0.03, 0.1),
                duration=0.4,
                dense=dense,
            )[0]

        raw = run(True)
        self.assertEqual(len(raw), 201)
        np.testing.assert_array_equal(raw[::25], run(False))
