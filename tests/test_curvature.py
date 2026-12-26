import unittest
from math import radians
from signals.curvature import interval

def fix(t, bearing, speed=10):
    return dict(seconds_elapsed=t,bearing=bearing,speed=speed)

class CurvatureTests(unittest.TestCase):
    def test_compass_wrap(self):
        self.assertEqual(interval(fix(0,359),fix(1,1)),(-2,10,-radians(2)/10))
        self.assertEqual(interval(fix(0,1),fix(1,359)),(2,10,radians(2)/10))

    def test_elapsed_time(self):
        self.assertEqual(interval(fix(0,60,8),fix(1.1,60,12)),(0,11,0))

    def test_gap_and_stops(self):
        for p in (fix(2,30),fix(1,30,0)):
            with self.assertRaises(ValueError):
                interval(fix(0,45),p)
