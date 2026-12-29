import unittest

import numpy as np

from skier.mountain import world
from skier.plane import Plane
from skier.policy_v2 import OBS_DIM_V2
from skier.recent import VALIDATION
from skier.rl import MuJoCoSkiEnv, train_starts
from skier.skis import body
from terrain.surface import Terrain


class RLTests(unittest.TestCase):
    def test_env_step_and_termination_on_synthetic_slope(self):
        # Smooth 15-deg downhill slope heading +x, open corridor in middle
        yy, xx = np.mgrid[0:200, 0:200]
        z = (200 - xx) * np.tan(np.radians(15.0))
        ground = Terrain(z.astype(np.float32), west=0.0, north=200.0)

        class MockSite:
            g = ground
            mask = np.ones((200, 200), dtype=np.uint8)
            clear = np.full((200, 200), 25.0, dtype=np.float32)

        p = Plane(dt=0.002, grip=1.0)
        mj_model = world(ground, p, body(p))
        env = MuJoCoSkiEnv(MockSite(), ground, mj_model, max_seconds=2.0)
        start = np.array([0.0, 50.0, 100.0, 10.0, 0.0])
        obs = env.reset(start, jitter=False)
        self.assertEqual(obs.shape, (OBS_DIM_V2,))
        self.assertTrue(np.all(np.isfinite(obs)))

        total_drop = 0.0
        for _ in range(5):
            obs, rew, term, trunc, info = env.step([0.0, 0.0])
            self.assertFalse(term)
            self.assertEqual(obs.shape, (OBS_DIM_V2,))
            self.assertTrue(np.isfinite(rew))
            total_drop += info["drop"]
        self.assertGreater(total_drop, 1.0)

    def test_numpy_forward_matches_torch(self):
        import torch
        from skier.policy_v2 import GaussianActor
        from skier.rl import Critic, _np_actor, _np_critic

        torch.manual_seed(0)
        actor = GaussianActor(OBS_DIM_V2, hidden=64, layers=2).eval()
        critic = Critic(OBS_DIM_V2, hidden=128, layers=2).eval()
        x = np.random.default_rng(0).standard_normal(OBS_DIM_V2).astype(np.float32)
        a_np = {k: v.detach().numpy() for k, v in actor.state_dict().items()}
        c_np = {k: v.detach().numpy() for k, v in critic.state_dict().items()}
        mu, std = _np_actor(x, a_np, layers=2)
        v = _np_critic(x, c_np, layers=2)
        with torch.no_grad():
            d = actor.dist(torch.from_numpy(x).unsqueeze(0))
            vt = float(critic(torch.from_numpy(x).unsqueeze(0)).item())
        np.testing.assert_allclose(mu, d.loc[0].numpy(), atol=1e-5)
        np.testing.assert_allclose(std, d.scale[0].numpy(), atol=1e-5)
        self.assertAlmostEqual(v, vt, places=5)

    def test_train_starts_excludes_validation_dates(self):
        from skier.free import Site

        site = Site()
        starts = train_starts(site)
        self.assertGreater(len(starts), 100)
        for key, _ in starts:
            day = key[:10]
            self.assertNotIn(day, VALIDATION)
