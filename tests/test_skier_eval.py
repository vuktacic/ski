import unittest

import numpy as np

from skier.score_eval import outcome, profile, sample, summarize
from skier.skis import simulate
from terrain.surface import Terrain


class Evaluation(unittest.TestCase):
    def test_matching(self):
        frames = np.zeros((3, 6))
        frames[:, 0] = [0, 1, 2]
        frames[:, 4] = [0, 10, 20]
        np.testing.assert_allclose(sample(frames, [0, 1.1, 2])[:, 1], [0, 11, 20])
        self.assertIsNone(sample(frames, [0, 2.1]))

    def test_bounded_left_crossing_north(self):
        a = np.radians([5, 15, 0, 345, 355])
        r = profile([np.column_stack([np.arange(5), 10 * np.sin(a), 10 * np.cos(a)])])
        self.assertEqual((r["turns"], r["left"], r["duration_s"]), (1, 1, 2))
        self.assertAlmostEqual(r["radius_m"], 20 / np.radians(30))

    def test_stop_is_retained(self):
        f, _ = simulate(
            Terrain(np.zeros((80, 80)), 0, 80),
            [0, 20, 40, 6, 0],
            lambda *args: (0, 0.9),
            duration=3,
            keep_stops=True,
        )
        self.assertLess(f[-1, 0], 3)
        r = outcome(
            {"frames": f, "guard_ticks": [0], "flag_frames": [], "metrics": {"drop": 0}}
        )
        self.assertEqual(r["ticks"] * 4, len(f))
        self.assertFalse(r["clear"])

    def test_final_tick_not_executed(self):
        f = np.arange(601)[:, None] / 20
        r = outcome(
            {
                "frames": f,
                "guard_ticks": [0, 150],
                "flag_frames": [600],
                "metrics": {"drop": 50},
            }
        )
        s = summarize([r])
        self.assertEqual(
            (s["complete"], s["clear"], s["overrides"], s["ticks"]), (1, 0, 1, 150)
        )
