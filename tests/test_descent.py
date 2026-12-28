import unittest

import numpy as np

from skier.descent import BASE, arrival_time


class Finish(unittest.TestCase):
    def test_both_conditions_must_hold_at_once(self):
        x, y = BASE
        frames = np.array(
            [
                [0, x, y, 930],
                [1, x + 150, y, 918],
                [2, x + 125, y, 925],
                [3, x, y, 918],
                [4, x, y, 932],
            ]
        )
        self.assertIsNone(arrival_time(frames[:2]))
        self.assertEqual(arrival_time(frames), 2)
        self.assertEqual(arrival_time(frames[2:]), 2)
