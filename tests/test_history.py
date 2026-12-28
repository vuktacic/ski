import unittest

import numpy as np
import torch

from skier.history import features, initial_pair


class VelocityHistory(unittest.TestCase):
    def test_order_and_heading(self):
        def window(offset):
            return features(
                [
                    {"speed_mps": 10, "bearing_deg": (b + offset) % 360}
                    for b in [270, 0, 90, 180, 0]
                ]
            )

        np.testing.assert_allclose(
            window(0), [0, 10, 10, 0, 0, -10, -10, 0, 10, 0], atol=1e-10
        )
        np.testing.assert_allclose(window(95), window(0), atol=1e-10)

    def test_same_start_and_trainable_history(self):
        speed, history = initial_pair(zero_history=True)
        x = torch.arange(30, dtype=torch.float32).reshape(3, 10)
        torch.testing.assert_close(speed(x[:, 8:9]), history(x))
        self.assertEqual(sum(p.numel() for p in history.parameters()), 106)
        self.assertTrue(history[0].weight.requires_grad)
