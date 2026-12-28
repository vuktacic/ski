import unittest

import numpy as np
import torch

from skier.speed_only import local_path, metrics, network


class SpeedForecast(unittest.TestCase):
    def test_axes(self):
        self.assertAlmostEqual(local_path(-3 + 4j, 0), 4 + 3j)
        self.assertAlmostEqual(local_path(3 - 4j, 90), 3 - 4j)

    def test_distances(self):
        pred = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
        np.testing.assert_allclose(
            metrics(pred, torch.zeros_like(pred)), [2.5, 2.5, 4.5]
        )

    def test_size(self):
        model = network()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 34)
        self.assertEqual(model(torch.zeros(3, 1)).shape, (3, 2))
