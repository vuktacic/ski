from unittest import TestCase
from baseline import detect, match, reversals, stretches


class BaselineTests(TestCase):
    def test_constant_and_step(self):
        data = [dict(seconds_elapsed=i * 0.016, z=0) for i in range(500)]
        self.assertEqual(detect(data), [])
        for p in data[250:]:
            p["z"] = 2
        peaks = detect(data)
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0][0], 4, delta=0.3)
        self.assertGreater(peaks[0][1], 1)

    def test_missing_sample(self):
        with self.assertRaises(ValueError):
            detect([dict(seconds_elapsed=t, z=0) for t in [0, 0.032]])

    def test_bearing_wrap(self):
        gps = [
            dict(seconds_elapsed=i, bearing=b) for i, b in enumerate([358, 1, 3, 359])
        ]
        self.assertEqual(reversals(gps), [2])

    def test_gap_and_stop(self):
        gps = [
            dict(seconds_elapsed=i, speed=0 if i == 16 else 8)
            for i in range(24)
            if i != 8
        ]
        self.assertEqual([len(g) for g in stretches(gps)], [8, 7, 7])

    def test_pairing(self):
        self.assertEqual(match([0.3, 0.9], [1]), [(0.9, 1)])
        self.assertEqual(match([0.3, 1.2], [1, 1.9]), [(0.3, 1), (1.2, 1.9)])
        self.assertEqual(match([1], [0.5, 1.6]), [(1, 0.5)])
        self.assertEqual(match([0, 3], [0.75, 3.76]), [(0, 0.75)])
