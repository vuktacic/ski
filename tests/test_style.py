import unittest

from signals.style import adjacent, matches, winter


class Style(unittest.TestCase):
    def test_winter(self):
        self.assertEqual(winter("2025-12-12"), winter("2026-03-14"))

    def test_adjacency(self):
        def arc(run, start, side):
            return {"run": run, "first": start, "last": start + 2, "side": side}

        a, b, c, d = arc(1, 1, "R"), arc(1, 3, "L"), arc(1, 7, "R"), arc(2, 9, "L")
        self.assertEqual(adjacent([a, b, c, d]), [(b, a)])

    def test_same_ground_different_winter(self):
        def row(day, t, lat, side=1):
            return (
                day,
                day,
                t,
                t,
                [(-123 + i * 0.0001 * side, lat) for i in range(-2, 3)],
                [10, 3, 0],
            )

        rows = [
            row("2024-12-01", 0, 49),
            row("2024-12-01", 1, 49),
            row("2025-01-01", 0, 49),
            row("2026-02-01", 0, 49.00002),
            row("2026-02-01", 5, 49.00003, -1),
        ]
        pairs = list(matches(rows, 15, 45))
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["early"], pairs[0]["late"]), (2025, 2026))
