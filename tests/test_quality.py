from unittest import TestCase
from dataset.quality import mark, REVIEW
from dataset.loader import quality_windows
from math import degrees


def track():
    return [
        dict(
            time_s=i,
            observed=True,
            lat=0,
            lon=degrees(i * 10 / 6371000),
            bearing_deg=90,
            speed_mps=10,
            east_mps=10,
            north_mps=0,
            altitude_m=100,
        )
        for i in range(8)
    ]


class QualityTests(TestCase):
    def test_context(self):
        a = track()
        a[3].update(observed=False, heading_risk_deg=2, left_index=2)
        a[1]["speed_mps"] = 60
        self.assertIn("bad_context", mark(a)[3])
        self.assertNotIn("bad_context", mark(a)[4])

    def test_exclude_only_estimate(self):
        a = track()
        a[3].update(observed=False, heading_risk_deg=20, left_index=2)
        self.assertEqual(mark(a)[3], {"uncertain"})
        self.assertFalse(mark(a)[4])

    def test_duplicate(self):
        a = track()
        a[1]["time_s"] = 0
        self.assertTrue(all("duplicate" in f for f in mark(a)[:2]))

    def test_turn_not_speed_jump(self):
        a = track()[:2]
        a[1].update(east_mps=-10, north_mps=0, bearing_deg=270, lon=0)
        self.assertEqual(mark(a)[0], {"rapid_turn"})
        self.assertFalse(mark(a)[0] - REVIEW)

    def test_rejected_row_breaks_window(self):
        a = track()
        for i, r in enumerate(a):
            r.update(run_id="r", eligible=i != 4)

        class DB:
            def execute(self, *args):
                return a

        self.assertEqual(len(list(quality_windows(DB(), "r", 4))), 1)
