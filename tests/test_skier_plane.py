import unittest
from importlib.util import find_spec
from math import hypot, atan2
from skier.plane import Plane, Skier, forces


class ForceTest(unittest.TestCase):
    def test_grip(self):
        p = Plane()
        budget = p.grip * p.mass * p.gravity[1]
        for brake in [0, 0.5, 0.8, 1]:
            f = forces(p, (0, 15), 1 / 15, brake)
            self.assertAlmostEqual(hypot(f.lateral, f.brake), budget)
            self.assertLess(f.lateral, f.lateral_request)
        f = forces(p, (0, 15), -1 / 15, 0)
        self.assertEqual(f.lateral, f.lateral_request)

    def test_resistance(self):
        p = Plane()
        a, b = [forces(p, (v, 0), 0, 0) for v in (10, 20)]
        self.assertEqual(a.snow, b.snow)
        self.assertAlmostEqual(4 * a.drag, b.drag)
        with self.assertRaises(ValueError):
            forces(p, (0, 0), 0, 1.1)


@unittest.skipUnless(find_spec("mujoco"), "Install mujoco for simulation tests")
class MotionTest(unittest.TestCase):
    def test_free_descent(self):
        p = Plane(glide=0, cda=0)
        sim = Skier(p)
        for _ in range(500):
            sim.step(0)
        self.assertAlmostEqual(sim.data.qvel[0], p.gravity[0])

    def test_traverse(self):
        for grip in (0, 1.5):
            sim = Skier(Plane(grip=grip), velocity=(0, 15))
            for _ in range(1500):
                sim.step(0)
            if grip:
                self.assertAlmostEqual(sim.data.qpos[0], 0)
                self.assertLess(sim.data.qvel[1], 15)
            else:
                self.assertGreater(sim.data.qpos[0], 10)

    def test_stop(self):
        sim = Skier(velocity=(10, 0))
        for _ in range(1500):
            sim.step(0, 1)
            self.assertGreaterEqual(sim.data.qvel[0], -1e-10)
        self.assertAlmostEqual(sim.data.qvel[0], 0)

    def test_linked_turns(self):
        sim = Skier(Plane(slope_deg=0, glide=0, cda=0), velocity=(10, 0))
        for k, target in [(1 / 20, 0.5), (-1 / 20, 0)]:
            for _ in range(500):
                sim.step(k)
            vx, vy = sim.data.qvel
            self.assertAlmostEqual(atan2(vy, vx), target, delta=0.001)
            self.assertAlmostEqual(hypot(vx, vy), 10, delta=0.01)
