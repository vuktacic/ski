import unittest

import numpy as np
import torch

from skier.closed_loop import Feedback, commands, rotate
from skier.plane import Plane


class LoopTest(unittest.TestCase):
    def test_turn_sign_and_rotation(self):
        for direction in [-1, 1]:
            path = rotate([20, 5 * direction], np.array([0, 1]))
            k, b = commands(path, np.array([0, 10]), 10, Plane())
            self.assertAlmostEqual(k, 10 * direction / 425)
            self.assertTrue(0 <= b <= 1)

    def test_feedback_displaces_seed(self):
        seen = []

        def model(x):
            seen.append(x.numpy().reshape(5, 2))
            return torch.tensor([[[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 4.0]]])

        seed = np.column_stack([np.arange(6.0, 11.0), np.zeros(5)])
        controller = Feedback(model, seed)
        for i in range(22):
            controller(0, 0, 10 + i / 5, 0, 10 + i / 5, Plane())
        np.testing.assert_allclose(seen[0], seed)
        np.testing.assert_allclose(seen[20][:, 0], [10, 11, 12, 13, 14])
        np.testing.assert_allclose(seen[21][:, 0], [10.2, 11.2, 12.2, 13.2, 14.2])
