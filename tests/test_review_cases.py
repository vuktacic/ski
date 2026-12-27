from unittest import TestCase
from signals.review_cases import reversal


class ReviewCases(TestCase):
    def test_midpoint(self):
        def event(bearings, times=(0, 1, 2)):
            return reversal(*[(t, 0, 0, 0, b, 10) for t, b in zip(times, bearings)])

        self.assertEqual(event([358, 3, 359]), ("left", 4))
        self.assertEqual(event([4, 359, 1]), ("right", 2))
        self.assertEqual(event([4, 4, 1]), ("none", 0))
        self.assertEqual(event([4, 359, 1], (0, 1, 3)), ("none", 0))
