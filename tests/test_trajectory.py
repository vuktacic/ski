import unittest

import torch

from skier.trajectory import network, weighted_loss


class Trajectory(unittest.TestCase):
    def test_shape_and_size(self):
        model = network()
        self.assertEqual(model(torch.zeros(5, 10)).shape, (5, 4, 2))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 160)

    def test_weights(self):
        pred = torch.zeros(3, 4, 2)
        pred[:, 0] = 1
        target = torch.zeros_like(pred)
        w = torch.tensor([4.0, 3.0, 2.0, 1.0])
        torch.testing.assert_close(
            weighted_loss(pred, target, torch.ones(4)), pred.square().mean()
        )
        self.assertAlmostEqual(weighted_loss(pred, target, w).item(), 0.4)
        self.assertAlmostEqual(weighted_loss(pred.flip(1), target, w).item(), 0.1)
