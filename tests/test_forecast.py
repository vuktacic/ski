import unittest

import numpy as np

from skier.forecast import forecast


def fix(t, v, b):
    return {"time_s": t, "speed_mps": v, "bearing_deg": b}


class Forecast(unittest.TestCase):
    def test_straight_and_stop(self):
        pred = forecast(fix(-1, 10, 90), fix(0, 5, 90), [1, 2, 3])
        np.testing.assert_allclose(pred[:2], [[5, 10, 15]] * 2, atol=1e-9)
        np.testing.assert_allclose(pred[2], [2.5] * 3, atol=1e-9)

    def test_wrap_and_mirror(self):
        for sign in [-1, 1]:
            pred = forecast(fix(-1, 10, (-10 * sign) % 360), fix(0, 10, 0), [9])
            radius = 180 / np.pi
            np.testing.assert_allclose(pred[1:], radius * (sign + 1j))

    def test_acceleration(self):
        pred = forecast(fix(-2, 6, 0), fix(0, 10, 0), [3])
        np.testing.assert_allclose(pred[:, 0], [30j, 30j, 39j])
