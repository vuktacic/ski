from unittest import TestCase
from signals.archive import candidates


def track():
    return [
        dict(
            seq=i,
            time_s=i,
            eligible=True,
            observed=True,
            bearing_deg=30 - 5 * i,
            speed_mps=10,
            heading_risk_deg=None,
            reasons="",
        )
        for i in range(5)
    ]


class ArchiveTurns(TestCase):
    def test_gap_modes(self):
        rows = track()
        rows[2].update(observed=False, heading_risk_deg=3)
        self.assertEqual(
            [(a["first"], a["last"]) for a in candidates(rows, False)], [(0, 1), (3, 4)]
        )
        (arc,) = candidates(rows, True)
        self.assertEqual(arc["inferred_fixes"], 1)
        self.assertEqual(arc["max_heading_risk_deg"], 3)

    def test_rejected_breaks_and_review_preserved(self):
        rows = track()
        rows[2].update(eligible=False, reasons="mismatch")
        rows[0]["reasons"] = "ascent_review"
        for mode in (False, True):
            a, b = candidates(rows, mode)
            self.assertEqual((a["last"], b["first"]), (1, 3))
            self.assertEqual(a["review_flags"], "ascent_review")
            self.assertFalse(a["bounded"] or b["bounded"])

    def test_empty(self):
        self.assertEqual(list(candidates([], True)), [])
