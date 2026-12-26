import unittest
from math import radians
from signals.turns import detect, merge, summarize


def track(*bearings):
    return [
        dict(seconds_elapsed=i, bearing=b, speed=10, bearingAccuracy=3)
        for i, b in enumerate(bearings)
    ]


class TurnTests(unittest.TestCase):
    def test_north_crossing(self):
        a, b, c = detect(track(0, 5, 355, 345, 350))
        self.assertTrue(b["bounded"])
        self.assertFalse(a["bounded"])
        self.assertEqual(b["side"], "L")
        self.assertAlmostEqual(b["radius_m"], 20 / radians(20))
        self.assertAlmostEqual(b["heading_evidence"], 20 / (18**0.5))
        self.assertAlmostEqual(b["curvature_cv"], 0)
        self.assertIsNone(c["curvature_cv"])
        self.assertEqual(summarize([a, b, c])["bounded"], 1)

    def test_breaks_and_small_correction(self):
        p = track(10, 5, 6, 4, 4, 2, 1, 0)
        p[6]["speed"] = 0
        arcs = list(detect(p))
        self.assertEqual([a["side"] for a in arcs], ["L", "R", "L", "L"])
        self.assertLess(arcs[1]["heading_evidence"], 1)
        self.assertFalse(arcs[2]["bounded"])
        p = track(30, 20, 10, 0)
        p[2]["seconds_elapsed"] = 3
        p[3]["seconds_elapsed"] = 4
        self.assertEqual(len(list(detect(p))), 2)

    def test_speed_and_length(self):
        p = track(90, 80, 70)
        p[0]["speed"] = 12
        (a,) = detect(p)
        self.assertEqual(a["loss_mps"], 2)
        self.assertEqual(a["length_m"], 21)
        self.assertAlmostEqual(a["swing_deg"], 20)

    def test_estimate_join(self):
        p = [(100, 0, 0, 0, 10, 10), (102, 0, 0, 0, 350, 10)]
        e = dict(
            after_index=0,
            observed=False,
            time=101,
            gap_seconds=2,
            bearing_deg=0,
            east_mps=0,
            north_mps=10,
            heading_risk_deg=3,
        )
        self.assertFalse(list(detect(list(merge(p, [])))))
        (a,) = detect(list(merge(p, [e])))
        self.assertEqual(a["inferred_fixes"], 1)
        self.assertEqual(a["max_heading_risk_deg"], 3)
        self.assertIsNone(a["heading_evidence"])
        with self.assertRaises(ValueError):
            list(merge(p, [dict(e, time=99)]))
