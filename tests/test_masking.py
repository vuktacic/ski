from unittest import TestCase
from masking import examples, inputs


class Masks(TestCase):
    def setUp(self):
        self.p = [[i, 0, i * 0.0001, 100, 90, 11] for i in range(7)]

    def test_hidden_fixes(self):
        a = list(examples(self.p, (2, 2, 2)))[0]
        for i in (1, 3, 5):
            self.p[i][1] = 0.00001
            self.p[i][4] = 100
        b = list(examples(self.p, (2, 2, 2)))[0]
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2], b[2])

    def test_two_queries(self):
        a, b = list(examples(self.p, (1, 3, 2)))
        self.assertEqual(a[0][:-1], b[0][:-1])
        self.assertEqual([a[0][-1], b[0][-1]], [1 / 3, 2 / 3])

    def test_irregular(self):
        self.assertEqual(list(examples(self.p, (1, 2, 3)))[0][0][6::3], [1, 3, 0.5])
        with self.assertRaises(ValueError):
            inputs([self.p[i] for i in [0, 1, 5, 6]], 1)


class TerrainMasks(TestCase):
    def test_hidden_altitude_ignored(self):
        from math import atan2
        from reconstruct import displacement

        rows = [[i, 0, i * 0.0001, 100 - i, 90, 11] for i in range(7)]
        original = list(examples(rows, (2, 2, 2), terrain=True))[0]
        rows[3][3] += 5
        self.assertEqual(original, list(examples(rows, (2, 2, 2), terrain=True))[0])
        self.assertEqual(original[0][13], -2)
        self.assertAlmostEqual(
            original[0][14], atan2(2, abs(displacement(rows[2], rows[4])))
        )
        self.assertEqual(original[0][:13], list(examples(rows, (2, 2, 2)))[0][0])
