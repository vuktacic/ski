import unittest

import numpy as np
from PIL import Image

from terrain.descent_movie import Graphics, profile


class ReplayGraphics(unittest.TestCase):
    def test_progress_follows_distance(self):
        frames = np.array([[0, 0, 0, 50], [1, 3, 4, 40], [2, 3, 4, 40], [3, 3, 19, 30]])
        x, y = profile(frames).T
        self.assertAlmostEqual((x[1] - x[0]) / (x[-1] - x[0]), 0.25)
        self.assertEqual(x[1], x[2])
        self.assertLess(y[0], y[-1])
        self.assertTrue(np.isfinite(profile(np.zeros((4, 4)))).all())

    def test_corner_and_fades(self):
        frames = np.zeros((4, 6))
        frames[:, 0] = [0, 1, 8, 10]
        graphics = Graphics(frames, "Black Mountain", 960)
        for i in range(4):
            image = Image.new("RGB", (960, 540), "white")
            graphics.draw(image, i)
            changed = np.any(np.asarray(image) != 255, axis=2)
            self.assertFalse(changed[:412].any())
            self.assertFalse(changed[:, 390:].any())
            self.assertEqual(bool(changed.any()), i in (1, 2))
