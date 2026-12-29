"""Clean continuous neural steering policy (v2) with skier-centric terrain perception.

Designed to be trained via behavioral cloning (BC) with exact left-right mirror
symmetry and then fine-tuned directly in MuJoCo via KL-regularized PPO.
"""

from collections import deque

import numpy as np
import torch
from torch import nn

from dataset.loader import connect
from dataset.quality import FROZEN
from terrain import ORIGIN

from .avoidance import Planner
from .free import BOUNDS, RAYS, angle, training_windows, wrap

RAY_DISTANCES = np.arange(2.0, 51.0, 2.0)  # 25 samples per ray, 2..50 m
MAX_RAY = 52.0
YAW_SCALE = 0.35  # rad/s normalization (~20 deg/s)
SPEED_CENTER = 11.0
SPEED_SCALE = 4.0
OBS_DIM_V1 = 11
OBS_DIM_V2 = 35


def features_v2(site, pos, v, prev_v):
    """35-dim skier-centric observation: kinematics (3) + local (4) + 7 rays x 4 (28)."""
    h = float(np.linalg.norm(v))
    prev_h = float(np.linalg.norm(prev_v))
    a = float(angle(v))
    prev_a = float(angle(prev_v))

    # Local terrain slope and clearance at current position
    n = site.g.normal(*pos)
    downhill = 9.81 * n[2] * n[:2]
    f = v / max(h, 1e-6)
    z_now = float(site.g.height(*pos))

    h_rows, w_cols = site.g.z.shape
    r0 = int(np.clip(np.floor(site.g.north - pos[1]), 0, h_rows - 1))
    c0 = int(np.clip(np.floor(pos[0] - site.g.west), 0, w_cols - 1))
    clear_now = float(site.clear[r0, c0])
    on_trail_now = float(site.mask[r0, c0] == 1)

    # 7 rays from -90 deg (right) to +90 deg (left), 2..50 m
    rays = a + RAYS
    d = RAY_DISTANCES[:, None]  # (25, 1)
    xy = pos + d[:, :, None] * np.stack([np.cos(rays), np.sin(rays)], axis=1)  # (25, 7, 2)
    rows = np.floor(site.g.north - xy[:, :, 1]).astype(int)
    cols = np.floor(xy[:, :, 0] - site.g.west).astype(int)
    in_bounds = (rows >= 0) & (rows < h_rows) & (cols >= 0) & (cols < w_cols)
    rows_c = np.clip(rows, 0, h_rows - 1)
    cols_c = np.clip(cols, 0, w_cols - 1)

    mask_vals = np.where(in_bounds, site.mask[rows_c, cols_c], 3)
    clear_vals = np.where(in_bounds, site.clear[rows_c, cols_c], 0.0)
    z_vals = site.g.z[rows_c, cols_c]

    blocked = mask_vals >= 2
    # 1. Obstacle distance along each ray
    ray_dist = np.where(blocked, d, MAX_RAY).min(axis=0)  # (7,)

    # 2. Elevation drop along each ray up to min(ray_dist - 2m, 30m)
    tip_idx = np.clip(((np.minimum(ray_dist - 2.0, 30.0)) // 2).astype(int), 0, len(RAY_DISTANCES) - 1)
    tip_z = z_vals[tip_idx, np.arange(len(RAYS))]
    ray_drop = np.clip((z_now - tip_z) / 10.0, -2.0, 2.0)

    # 3. Minimum clearance along each ray within first 24 m (or up to obstacle)
    near_mask = d <= np.maximum(2.0, np.minimum(ray_dist[None, :], 24.0))
    ray_clear = np.where(near_mask, clear_vals, 30.0).min(axis=0)
    ray_clear = np.clip(ray_clear, 0.0, 20.0) / 10.0 - 1.0

    # 4. On-trail fraction along each ray within first 36 m
    trail_mask = d <= 36.0
    ray_trail = (mask_vals == 1).astype(np.float32)
    ray_trail = (ray_trail * trail_mask).sum(axis=0) / trail_mask.sum(axis=0)

    return np.concatenate(
        [
            np.array(
                [
                    (h - SPEED_CENTER) / SPEED_SCALE,
                    wrap(a - prev_a) / 0.4,
                    (h - prev_h) / 3.0,
                    float(downhill @ f) / 3.0,
                    float(downhill @ np.array([-f[1], f[0]])) / 3.0,
                    np.clip(clear_now, 0.0, 30.0) / 15.0 - 1.0,
                    on_trail_now,
                ],
                dtype=np.float32,
            ),
            (ray_dist / 26.0 - 1.0).astype(np.float32),
            ray_drop.astype(np.float32),
            ray_clear.astype(np.float32),
            ray_trail.astype(np.float32),
        ]
    )


def mirror_obs(x):
    """Exact left-right reflection of v1 (11-dim) or v2 (35-dim) observations."""
    m = x.clone() if isinstance(x, torch.Tensor) else np.array(x, copy=True)
    dim = m.shape[-1]
    if dim == OBS_DIM_V1:
        m[..., 1] = -m[..., 1]
        m[..., 3] = -m[..., 3]
        m[..., 4:11] = (
            torch.flip(m[..., 4:11], dims=[-1])
            if isinstance(m, torch.Tensor)
            else m[..., 4:11][..., ::-1]
        )
    elif dim == OBS_DIM_V2:
        m[..., 1] = -m[..., 1]
        m[..., 4] = -m[..., 4]
        for start in (7, 14, 21, 28):
            sl = slice(start, start + 7)
            m[..., sl] = (
                torch.flip(m[..., sl], dims=[-1])
                if isinstance(m, torch.Tensor)
                else m[..., sl][..., ::-1]
            )
    else:
        raise ValueError(f"Unsupported obs dim {dim}")
    return m


def mirror_actions(a):
    """Exact left-right reflection of continuous actions [yaw_rate, speed]."""
    m = a.clone() if isinstance(a, torch.Tensor) else np.array(a, copy=True)
    m[..., 0] = -m[..., 0]
    return m


def load_examples(site, dates, *, feature_mode="v2", full=True, horizon=2):
    """Load Cypress supervised windows for continuous (yaw_rate, target_speed) BC."""
    from pyproj import Transformer

    proj = Transformer.from_crs(4326, 3157, always_xy=True)
    xs, ys, days = [], [], []
    west, south, east, north_edge = BOUNDS
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where split='train' and resort='Cypress Mountain' order by run_id"
        ):
            if r["day"] not in dates:
                continue
            for w in training_windows(db, r["run_id"], assisted=full, full=full):
                now = w[1]
                lon, lat = now["lon"], now["lat"]
                xy = np.array(proj.transform(lon, lat))
                north = np.array(proj.transform(lon, lat + 1e-5)) - xy
                pos = xy - ORIGIN
                if not (
                    west + 45 < pos[0] < east - 45
                    and south + 45 < pos[1] < north_edge - 45
                ):
                    continue
                az = np.arctan2(*north) + np.radians([f["bearing_deg"] for f in w])
                speeds = np.array([f["speed_mps"] for f in w], dtype=np.float64)
                vels = speeds[:, None] * np.column_stack([np.sin(az), np.cos(az)])
                if feature_mode == "v2":
                    feat = features_v2(site, pos, vels[1], vels[0])
                elif feature_mode == "v1":
                    # Match v1's exact velocity scaling convention
                    v_scaled = now["speed_mps"] * np.column_stack([np.sin(az), np.cos(az)])
                    feat = site.features(pos, v_scaled[1], v_scaled[0]).astype(np.float32)
                else:
                    raise ValueError(f"Unknown feature_mode {feature_mode}")
                if horizon == 1:
                    yaw_rate = float(wrap(az[1] - az[2]))
                    target_speed = float(speeds[2])
                elif horizon == 2:
                    yaw_rate = float(wrap(az[1] - az[3]) / 2.0)
                    target_speed = float(speeds[3])
                else:
                    raise ValueError(f"Unsupported horizon {horizon}")
                xs.append(feat)
                ys.append(
                    [
                        yaw_rate / YAW_SCALE,
                        (target_speed - SPEED_CENTER) / SPEED_SCALE,
                    ]
                )
                days.append(r["day"])
    return (
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.asarray(ys), dtype=torch.float32),
        days,
    )


class GaussianActor(nn.Module):
    """Compact MLP Gaussian policy over normalized [yaw_rate, target_speed]."""

    def __init__(self, obs_dim=OBS_DIM_V2, hidden=64, layers=2):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.layers = layers
        blocks = []
        in_dim = obs_dim
        for _ in range(layers):
            blocks.extend([nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh()])
            in_dim = hidden
        self.net = nn.Sequential(*blocks)
        self.mean = nn.Linear(hidden, 2)
        self.log_std = nn.Parameter(torch.full((2,), -0.7))

    def dist(self, x):
        mu = self.mean(self.net(x))
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5))
        return torch.distributions.Normal(mu, std)

    def forward(self, x):
        return self.mean(self.net(x))

    def config(self):
        return dict(obs_dim=self.obs_dim, hidden=self.hidden, layers=self.layers)


class ContinuousPolicy:
    """Closed-loop MuJoCo controller driven directly by a GaussianActor."""

    def __init__(
        self,
        site,
        ground,
        actor,
        seed,
        *,
        feature_mode="v2",
        cadence_ticks=1,
        stochastic=False,
        temp=1.0,
        use_guard=False,
        guard_clearance=4.0,
        max_k=0.14,
    ):
        self.site = site
        self.g = ground
        self.actor = actor
        self.feature_mode = feature_mode
        self.cadence_ticks = cadence_ticks
        self.stochastic = stochastic
        self.temp = temp
        self.use_guard = use_guard
        self.guard_clearance = guard_clearance
        self.max_k = max_k
        self.rng = np.random.default_rng(seed)
        self.history = deque(maxlen=6)
        self.tick = 0
        self.yaw_rate = 0.0
        self.target_speed = SPEED_CENTER
        self.interventions = []
        self.decisions = []
        if use_guard:
            west = int(ground.west - site.g.west)
            north = int(site.g.north - ground.north)
            self.guard = Planner(
                ground,
                site.mask[
                    north : north + ground.z.shape[0], west : west + ground.z.shape[1]
                ],
            )
        else:
            self.guard = None

    def _obs(self, pos, v):
        prev_v = self.history[0]
        if self.feature_mode == "v2":
            return features_v2(self.site, pos, v, prev_v)
        return self.site.features(pos, v, prev_v).astype(np.float32)

    @torch.inference_mode()
    def __call__(self, col, row, vx, vy, speed, p):
        pos = np.array([col + self.g.west, self.g.north - row])
        v = np.array([vx, vy])
        self.history.append(v)
        h = float(np.linalg.norm(v))
        if h < 0.5:
            raise ValueError("Stopped")
        if self.tick % self.cadence_ticks == 0:
            x = torch.from_numpy(self._obs(pos, v)).unsqueeze(0)
            dist = self.actor.dist(x)
            if self.stochastic:
                noise = torch.from_numpy(self.rng.standard_normal(2).astype(np.float32))
                act = (dist.loc[0] + self.temp * dist.scale[0] * noise).numpy()
            else:
                act = dist.loc[0].numpy()
            self.yaw_rate = float(np.clip(act[0] * YAW_SCALE, -0.75, 0.75))
            self.target_speed = float(np.clip(SPEED_CENTER + act[1] * SPEED_SCALE, 5.5, 17.5))
            self.decisions.append([self.tick / 5.0, self.yaw_rate, self.target_speed])
        self.tick += 1

        k = float(np.clip(self.yaw_rate / max(h, 2.0), -self.max_k, self.max_k))
        n = self.g.normal(*pos)
        free = (
            9.81 * (v @ n[:2]) / (n[2] * max(speed, 0.5))
            - p.glide * 9.81 * n[2]
            - 0.5 * p.rho * p.cda * speed**2 / p.mass
        )
        brake = float(np.clip((free + (h - self.target_speed) / 1.3) / (p.grip * 9.81 * n[2]), 0.0, 1.0))

        if self.use_guard:
            t = np.arange(0.1, 2.11, 0.1)
            yaw = angle(v) + t * np.clip(k * speed, -8 / max(speed, 1.0), 8 / max(speed, 1.0))
            pts = pos + 0.1 * h * np.cumsum(np.column_stack([np.cos(yaw), np.sin(yaw)]), axis=0)
            h_rows, w_cols = self.site.g.z.shape
            rows = np.clip(np.floor(self.site.g.north - pts[:, 1]).astype(int), 0, h_rows - 1)
            cols = np.clip(np.floor(pts[:, 0] - self.site.g.west).astype(int), 0, w_cols - 1)
            if self.site.clear[rows, cols].min() < self.guard_clearance:
                self.interventions.append(self.tick - 1)
                return self.guard(col, row, vx, vy, speed, p)
            self.guard.previous = k
        return k, brake
