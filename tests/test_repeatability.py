import unittest

import numpy as np

from signals.repeatability import describe, match


class Repeatability(unittest.TestCase):
    def test_wrap_and_direction_changes(self):
        rows = [
            {"time_s": i, "bearing_deg": b, "speed_mps": 10 + i}
            for i, b in enumerate([358, 1, 359, 1, 2])
        ]
        np.testing.assert_allclose(describe(rows), [12, 2, 4])

    def test_matches_by_day_and_location(self):
        def row(day, run, y, sign=1):
            return (
                day,
                run,
                0,
                3,
                [(-123 + i * sign * 0.0001, 49 + y) for i in range(-2, 3)],
                [12, 4, 0],
            )

        rows = [
            row("a", "one", 0),
            row("a", "two", 0.00005),
            row("b", "three", 0.00003),
            row("b", "far", 0.01),
            row("b", "wrong", 0, -1),
        ]
        ids, *_ = match(rows)
        self.assertEqual(ids.tolist(), [[0, 1, 2, 3], [1, 0, 2, 3]])
