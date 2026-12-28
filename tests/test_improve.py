import unittest

import numpy as np
import torch

from skier.improve import SIZES, gravity_features, net


class Improvements(unittest.TestCase):
    def test_gravity(self):
        n = np.array([0.6, 0, 0.8])
        np.testing.assert_allclose(
            gravity_features(n, np.array([10.0, 0.0])), [9.81 * 0.48, 0]
        )
        np.testing.assert_allclose(
            gravity_features(n, np.array([0.0, 5.0])), [0, -9.81 * 0.48]
        )
        np.testing.assert_allclose(
            gravity_features(np.array([0.0, 0.0, 1.0]), np.ones(2)), [0, 0]
        )

    def test_same_initial_predictions(self):
        x = torch.randn(8, 12)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            motion = net([32])
            torch.manual_seed(1)
            slope = net([32], True)
        torch.testing.assert_close(motion(x[:, :10]), slope(x))
        self.assertTrue(slope[0].weight.requires_grad)

    def test_sizes(self):
        for size, count in zip(SIZES.values(), [160, 616, 5384, 18952]):
            model = net(size)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(model(torch.zeros(2, 10)).shape, (2, 4, 2))
