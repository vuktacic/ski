import unittest

import numpy as np
import torch

from skier.free import Site
from skier.policy_v2 import (
    OBS_DIM_V1,
    OBS_DIM_V2,
    GaussianActor,
    features_v2,
    mirror_actions,
    mirror_obs,
)


class PolicyV2Tests(unittest.TestCase):
    def test_mirror_involution(self):
        for dim in (OBS_DIM_V1, OBS_DIM_V2):
            x = torch.randn(8, dim)
            torch.testing.assert_close(mirror_obs(mirror_obs(x)), x)
        a = torch.randn(8, 2)
        torch.testing.assert_close(mirror_actions(mirror_actions(a)), a)
        self.assertTrue(torch.allclose(mirror_actions(a)[:, 0], -a[:, 0]))
        self.assertTrue(torch.allclose(mirror_actions(a)[:, 1], a[:, 1]))

    def test_features_v2_finite_and_bounded(self):
        site = Site()
        pos = np.array([-400.0, -350.0])
        v = np.array([8.0, 9.0])
        prev_v = np.array([7.5, 8.5])
        feat = features_v2(site, pos, v, prev_v)
        self.assertEqual(feat.shape, (OBS_DIM_V2,))
        self.assertTrue(np.all(np.isfinite(feat)))

    def test_features_v2_exact_physical_mirror_on_symmetric_terrain(self):
        class FlatSite:
            class G:
                west = -100.0
                north = 100.0
                z = np.zeros((200, 200), dtype=np.float32)

                def height(self, x, y):
                    return 0.0

                def normal(self, x, y):
                    return np.array([0.0, 0.0, 1.0])

            g = G()
            mask = np.ones((200, 200), dtype=np.uint8)
            clear = np.full((200, 200), 20.0, dtype=np.float32)

        fs = FlatSite()
        # Place a blocked strip symmetric around pixel center y=0.5 (row 99)
        fs.mask[:89, :] = 2  # rows 0..88 (distance > 10.5 m to the left)
        pos = np.array([0.5, 0.5])
        v = np.array([10.0, 0.0])
        prev_v = np.array([9.5, -1.0])  # turning left (+yaw)
        f_left = features_v2(fs, pos, v, prev_v)

        # Mirror terrain: blocked strip on right (-y) side, turning right (-yaw)
        fs.mask[:, :] = 1
        fs.mask[110:, :] = 2  # rows 110..199 (symmetric around row 99)
        f_right = features_v2(fs, pos, v, np.array([9.5, 1.0]))
        np.testing.assert_allclose(mirror_obs(f_left), f_right, atol=1e-5)

    def test_actor_forward_and_dist(self):
        actor = GaussianActor(OBS_DIM_V2, hidden=64, layers=2)
        x = torch.randn(4, OBS_DIM_V2)
        d = actor.dist(x)
        self.assertEqual(d.loc.shape, (4, 2))
        self.assertEqual(d.scale.shape, (4, 2))
        self.assertTrue(torch.all(d.scale > 0))
