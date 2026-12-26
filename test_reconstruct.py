from unittest import TestCase
from reconstruct import angle, example, interpolate, velocity, windows


class ReconstructionTests(TestCase):
    def test_endpoints(self):
        args = (8 + 9j, 2 - 3j, 2 + 4j, 4)
        self.assertEqual(interpolate(*args, 0), (0, args[1]))
        self.assertEqual(interpolate(*args, 4), (args[0], args[2]))

    def test_constant_velocity(self):
        self.assertEqual(interpolate(12 + 16j, 3 + 4j, 3 + 4j, 4, 2), (6 + 8j, 3 + 4j))

    def test_wrap(self):
        self.assertAlmostEqual(
            angle(*(velocity([0, 0, 0, 0, h, 10]) for h in (359, 1))), 2
        )

    def test_target_is_hidden(self):
        w = [[i, 0, 0, 0, 0, 8] for i in range(3)]
        a, b = example(w)
        w[1][1:3] = [0.0001, -0.00001]
        w[1][4:] = [30, 10]
        c, d = example(w)
        self.assertEqual(a, c)
        self.assertNotEqual(b, d)
        self.assertGreater(d[0][2], 0)
        self.assertEqual(len(list(windows(w, 2))), 1)
        w[2][0] = 4
        self.assertFalse(list(windows(w, 2)))


class PolarTests(TestCase):
    def test_wrap_and_direction(self):
        from cmath import rect
        from math import radians
        from reconstruct import polar_velocity

        for sign in (-1, 1):
            a, b = rect(8, radians(359 * sign)), rect(12, radians(sign))
            self.assertAlmostEqual(polar_velocity(a, b, 0.5), 10)
            self.assertAlmostEqual(polar_velocity(a, b, 0), a)
            self.assertAlmostEqual(polar_velocity(a, b, 1), b)
        self.assertAlmostEqual(polar_velocity(10, 10j, 0.25), rect(10, radians(22.5)))
