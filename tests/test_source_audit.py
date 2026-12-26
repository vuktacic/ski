from unittest import TestCase
from dataset.source_audit import align, mismatch, splice, summarize
from math import degrees


def point(t, x=0, bearing=90):
    return (t, 0, degrees(x / 6371000), 100, bearing, 10)


class SourceAuditTests(TestCase):
    def test_matching(self):
        p = list(map(point, [1, 2, 3, 4, 4, 5]))
        r = list(map(point, [1.003, 2.01, 3, 3.001, 4, 5]))
        self.assertEqual(list(align(p, r)), [0, None, None, None, None, 5])

    def test_vector(self):
        self.assertAlmostEqual(mismatch(point(0), point(2, 20)), 0)
        self.assertAlmostEqual(mismatch(point(0), point(1, -10)), 20)

    def test_seams(self):
        p = [point(0), point(1, 10), point(2, -10), point(3, 0)]
        r = [point(0), point(1, 100), point(2, 110), point(3, 0)]
        self.assertEqual(splice(p, r, list(range(4)))["new_severe"], 2)
        self.assertEqual(splice(p, r, [0, None, 2, 3])["boundaries"], 0)

    def test_severity(self):
        stats = summarize([(11, 1), (13, 14), (0, 15)])
        self.assertEqual(stats["both_bad"], 1)
        self.assertEqual(stats["raw_under3_when_processed_bad"], 1)
