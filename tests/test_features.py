from unittest import TestCase
from features import make_row, flags


class FeatureTests(TestCase):
    def setUp(self):
        self.p = [[i, i * 0.0001, 0, 100 - i, 0, 11] for i in range(5)]

    def test_hidden_values(self):
        a = make_row(self.p, 1)
        self.p[2][1:] = [0, 0, 90, 30, 12]
        b = make_row(self.p, 1)
        self.assertEqual(a["features"], b["features"])
        self.assertEqual(a["baseline"], b["baseline"])
        self.assertNotEqual(a["residual"], b["residual"])

    def test_context(self):
        a = make_row(self.p, 1)
        self.p[4][4] = 90
        b = make_row(self.p, 1)
        self.assertEqual(a["features"][:8], b["features"][:8])
        self.assertNotEqual(a["features"][8:], b["features"][8:])
        self.assertAlmostEqual(b["features"][-1], -11)
        self.p[4][0] += 5
        self.assertIsNone(make_row(self.p, 1))

    def test_flags(self):
        self.assertFalse(flags(self.p))
        self.p[2][3] -= 100
        self.p[2][5] = 113
        self.assertEqual(flags(self.p), ["speed", "altitude_step"])
