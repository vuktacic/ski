import unittest

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from skier.free import Policy, Site, network, turns
from skier.plane import Plane
from terrain.surface import Terrain


class Free(unittest.TestCase):
    def setUp(self):
        self.site = Site.__new__(Site)
        self.site.g = Terrain(np.zeros((200, 200)), 0, 200)
        self.site.mask = np.ones((200, 200), dtype=np.uint8)

    def policy(self):
        self.site.clear = distance_transform_edt(self.site.mask < 2)
        return Policy(self.site, self.site.g, network(), 2028)

    def test_sensor_and_guard(self):
        self.site.mask[:, 108:] = 2
        v = np.array([10.0, 0.0])
        x = self.site.features(np.array([100.0, 100.0]), v, v)
        self.assertAlmostEqual(x[7], 8 / 22 - 1)
        self.assertEqual(x.shape, (11,))
        policy = self.policy()
        policy(100, 100, 10, 0, 10, Plane())
        self.assertEqual(policy.interventions, [0])

    def test_network_controls_open_snow(self):
        for sign in [1, -1]:
            p = self.policy()
            with torch.no_grad():
                p.model[-1].bias[5 + sign] = 100
            k, b = p(100, 100, 10, 0, 10, Plane())
            self.assertGreater(k * sign, 0)
            self.assertEqual(p.interventions, [])
            self.assertTrue(0 <= b <= 1)

    def test_turns_ignore_wrap_and_small_corrections(self):
        f = np.zeros((7, 6))
        angle = np.radians([170, -175, -161, -164, -160, 169, 155])
        f[:, 4:6] = np.column_stack([np.cos(angle), np.sin(angle)])
        np.testing.assert_allclose(turns(f), [30, -45])

    def test_trace_uses_real_sensor_and_guard_cadences(self):
        self.site.mask[:, 108:] = 2
        policy = self.policy()
        policy.trace = {"rays": [], "projection": []}
        for _ in range(11):
            policy(100, 100, 10, 0, 10, Plane())
        rays = np.array(policy.trace["rays"])
        self.assertEqual(rays.shape, (2, 7, 2))
        np.testing.assert_allclose(rays[:, 3], [[108, 100]] * 2)
        self.assertEqual(np.shape(policy.trace["projection"]), (11, 21, 2))
        self.assertTrue(policy.interventions)
