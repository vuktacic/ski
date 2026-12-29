"""KL-regularized PPO fine-tuning directly in 500 Hz MuJoCo on Cypress Mountain.

Initializes a continuous GaussianActor from behavioral cloning (pi_BC) and
fine-tunes it on TRAIN-date Cypress launches only, without the scripted
terrain-screening heuristic or Planner override. VALIDATION dates remain
strictly held out for evaluation.
"""

import argparse
import copy
import json
import multiprocessing as mp
import time
from collections import deque
from math import atan2, hypot, sin, sqrt, tan
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from terrain.surface import Terrain

from .bc import evaluate_actor, load_actor, save_actor
from .descent import launches as descent_launches
from .evaluate import launches as short_launches
from .free import BOUNDS, ROOT, SEED, Site, angle
from .mountain import project_fixes, world
from .plane import Plane
from .policy_v2 import (
    OBS_DIM_V2,
    SPEED_CENTER,
    SPEED_SCALE,
    YAW_SCALE,
    GaussianActor,
    features_v2,
    mirror_actions,
    mirror_obs,
)
from .recent import TRAIN
from .skis import RADIUS, angles, body, clip

OUT = ROOT / "overnight" / "rl"


def train_starts(site, min_spacing_s=12.0, min_clear=2.0):
    """Collect diverse starting states strictly from TRAIN dates on Cypress."""
    west, south, east, north_edge = BOUNDS
    selected = []
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where split='train' and resort='Cypress Mountain' order by day,run_number"
        ):
            if r["day"] not in TRAIN:
                continue
            last_t = -np.inf
            for w in quality_windows(db, r["run_id"], 4, assisted=True):
                fix = w[1]
                if fix["time_s"] - last_t < min_spacing_s:
                    continue
                selected.append((f"{r['day']}-{r['run_number']}-{fix['seq']}", fix))
                last_t = fix["time_s"]
    if not selected:
        return []
    projected = project_fixes([fix for _, fix in selected])
    starts = []
    for (key, _), st in zip(selected, projected):
        st = st.copy()
        st[0] = 0.0
        x, y = st[1], st[2]
        if not (west + 90 < x < east - 90 and south + 90 < y < north_edge - 90):
            continue
        row = int(np.floor(site.g.north - y))
        col = int(np.floor(x - site.g.west))
        if site.mask[row, col] >= 2 or site.clear[row, col] < min_clear:
            continue
        starts.append((key, st))
    return starts


class MuJoCoSkiEnv:
    """5 Hz RL wrapper around the exact 500 Hz MuJoCo coupled-skis physics."""

    def __init__(
        self,
        site,
        ground,
        mj_model,
        *,
        dt=0.002,
        control_dt=0.2,
        max_seconds=40.0,
        max_k=0.14,
        progress_coef=0.35,
        clear_coef=0.12,
        clear_margin=4.0,
        trail_coef=0.04,
        speed_coef=0.08,
        smooth_coef=0.03,
        hit_penalty=5.0,
        stop_penalty=4.0,
    ):
        self.site = site
        self.g = ground
        self.p = Plane(dt=dt, grip=1.0)
        self.m = mj_model
        self.d = mj.MjData(mj_model)
        self.substeps = round(control_dt / dt)
        self.control_dt = control_dt
        self.max_steps = round(max_seconds / control_dt)
        self.max_k = max_k
        self.progress_coef = progress_coef
        self.clear_coef = clear_coef
        self.clear_margin = clear_margin
        self.trail_coef = trail_coef
        self.speed_coef = speed_coef
        self.smooth_coef = smooth_coef
        self.hit_penalty = hit_penalty
        self.stop_penalty = stop_penalty

        self.pads = [
            self.m.geom(name + end).id
            for name in ("left", "right")
            for end in ("front", "rear")
        ]
        self.left_ids = {self.m.geom(k).id for k in ("leftfront", "leftrear")}
        self.history = deque(maxlen=6)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0

    def reset(self, start, rng=None, jitter=True):
        mj.mj_resetData(self.m, self.d)
        _, x, y, vx, vy = start
        if jitter and rng is not None:
            # Small realistic start perturbation (<=1.5 m, <=8 deg, <=10% speed)
            ang = atan2(vy, vx) + float(rng.uniform(-0.14, 0.14))
            sp = float(np.clip(hypot(vx, vy) * rng.uniform(0.9, 1.1), 5.5, 16.0))
            vx, vy = sp * np.cos(ang), sp * np.sin(ang)
            nx = x + float(rng.uniform(-1.5, 1.5))
            ny = y + float(rng.uniform(-1.5, 1.5))
            r = int(np.clip(np.floor(self.site.g.north - ny), 0, self.site.g.z.shape[0] - 1))
            c = int(np.clip(np.floor(nx - self.site.g.west), 0, self.site.g.z.shape[1] - 1))
            if self.site.mask[r, c] < 2 and self.site.clear[r, c] >= 2.5:
                x, y = nx, ny

        n = self.g.normal(x, y)
        yaw = atan2(vy, vx)
        self.d.qpos[:] = [x, y, self.g.height(x, y) + RADIUS / n[2], yaw, *angles(n, yaw), 0.0]
        self.d.qvel[:3] = [vx, vy, -(vx * n[0] + vy * n[1]) / n[2]]
        mj.mj_forward(self.m, self.d)

        self.history.clear()
        v = np.array([vx, vy], dtype=np.float64)
        self.history.append(v)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        return features_v2(self.site, np.array([x, y]), v, v)

    def step(self, action):
        act = np.asarray(action, dtype=np.float32)
        yaw_rate = float(np.clip(act[0] * YAW_SCALE, -0.75, 0.75))
        target_speed = float(np.clip(SPEED_CENTER + act[1] * SPEED_SCALE, 5.5, 17.5))

        z_before = float(self.d.qpos[2])
        p = self.p
        dt = p.dt
        h_rows, w_cols = self.site.g.z.shape

        # Compute curvature & brake once per 5 Hz control tick (identical to ContinuousPolicy)
        x, y = float(self.d.qpos[0]), float(self.d.qpos[1])
        n0 = self.g.normal(x, y)
        vel0 = self.d.qvel[:3]
        tan0 = vel0 - n0 * (vel0 @ n0)
        speed0 = float(np.linalg.norm(tan0))
        h0 = float(hypot(vel0[0], vel0[1]))
        k = float(np.clip(yaw_rate / max(h0, 2.0), -self.max_k, self.max_k))
        free = (
            9.81 * (vel0[0] * n0[0] + vel0[1] * n0[1]) / (n0[2] * max(speed0, 0.5))
            - p.glide * 9.81 * n0[2]
            - 0.5 * p.rho * p.cda * speed0**2 / p.mass
        )
        brake = float(
            np.clip((free + (h0 - target_speed) / 1.3) / (p.grip * 9.81 * n0[2]), 0.0, 1.0)
        )

        hit_obstacle = False
        out_of_bounds = False
        min_clear_step = 30.0

        for s in range(self.substeps):
            x, y, z, yaw, pitch, roll, lean = self.d.qpos
            col, row = x - self.g.west, self.g.north - y
            if not (2 < col < self.g.z.shape[1] - 2 and 2 < row < self.g.z.shape[0] - 2):
                out_of_bounds = True
                break
            mj.mj_step1(self.m, self.d)
            n = self.g.normal(x, y)
            velocity = self.d.qvel[:3]
            tangent = velocity - n * (velocity @ n)
            speed = float(np.linalg.norm(tangent))
            axis = self.d.xmat[1].reshape(3, 3)[:, 0]
            ski = axis - n * (axis @ n)
            ski /= np.linalg.norm(ski)
            forward = tangent / speed if speed > 0.2 else ski
            left = np.cross(n, forward)
            load = 9.81 * n[2]
            limit = load * p.grip
            brake_acc = min(
                brake * limit, max(0.0, speed / dt - 9.81 * forward[2] - p.glide * load)
            )
            remaining = sqrt(max(0.0, limit**2 - brake_acc**2))
            request = clip(speed * speed * k + 9.81 * left[2], remaining)
            lean_goal = atan2(request, load)
            slip = atan2(ski @ left, ski @ forward)
            lat = clip(load * tan(lean) + 3.0 * speed * sin(slip), remaining)
            target_pitch, target_roll = angles(n, yaw)
            torque = self.d.qfrc_applied[3:]
            torque[0] = clip(-320 * slip + 65 * (speed * k - self.d.qvel[3]), 180)
            torque[1] = clip(4500 * (target_pitch - pitch) - 300 * self.d.qvel[4], 550)
            torque[2] = clip(6500 * (target_roll - roll) - 300 * self.d.qvel[5], 600)
            torque[3] = clip(1800 * (lean_goal - lean) - 180 * self.d.qvel[6], 400)
            force = -0.5 * p.rho * p.cda * np.linalg.norm(velocity) * velocity
            if self.d.ncon:
                resist = min(p.glide * load + brake_acc, speed / dt)
                if speed < 0.5 and brake > 0:
                    gravity = np.array([0.0, 0.0, -9.81]) + load * n
                    hold = -gravity - 25 * tangent
                    hold *= min(
                        1.0,
                        (brake * limit + p.glide * load) / max(np.linalg.norm(hold), 1e-8),
                    )
                    force += p.mass * hold
                    torque[0] = -65 * self.d.qvel[3]
                else:
                    force += p.mass * (lat * left - resist * forward)
            self.d.qfrc_applied[:3] = force
            mj.mj_step2(self.m, self.d)

            if s % 25 == 24:
                pads_xy = self.d.geom_xpos[self.pads, :2]
                pr = np.clip(np.floor(self.site.g.north - pads_xy[:, 1]).astype(int), 0, h_rows - 1)
                pc = np.clip(np.floor(pads_xy[:, 0] - self.site.g.west).astype(int), 0, w_cols - 1)
                if np.any(self.site.mask[pr, pc] >= 2):
                    hit_obstacle = True
                    break
                min_clear_step = min(min_clear_step, float(self.site.clear[pr, pc].min()))

        self.step_count += 1
        x, y, z = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
        v = np.array([self.d.qvel[0], self.d.qvel[1]], dtype=np.float64)
        h = float(np.linalg.norm(v))
        self.history.append(v)

        r_idx = int(np.clip(np.floor(self.site.g.north - y), 0, h_rows - 1))
        c_idx = int(np.clip(np.floor(x - self.site.g.west), 0, w_cols - 1))
        on_trail = self.site.mask[r_idx, c_idx] == 1

        drop = z_before - z
        r_prog = self.progress_coef * float(np.clip(drop, -1.0, 2.5))
        r_clear = -self.clear_coef * max(0.0, self.clear_margin - min_clear_step) ** 2
        r_trail = self.trail_coef if on_trail else -self.trail_coef
        r_speed = -self.speed_coef * (
            max(0.0, h - 16.5) ** 2 + max(0.0, 6.5 - h) ** 2
        )
        r_smooth = -self.smooth_coef * float(np.sum((act - self.prev_action) ** 2))
        self.prev_action = act.copy()

        reward = r_prog + r_clear + r_trail + r_speed + r_smooth

        stopped = (h < 0.8) or (self.step_count > 10 and h < 1.5)
        terminated = False
        truncated = False
        reason = "ok"
        if hit_obstacle:
            reward -= self.hit_penalty
            terminated = True
            reason = "hit"
        elif stopped:
            reward -= self.stop_penalty
            terminated = True
            reason = "stop"
        elif out_of_bounds or self.step_count >= self.max_steps:
            truncated = True
            reason = "timeout"

        obs = features_v2(self.site, np.array([x, y]), v, self.history[0])
        return obs, float(reward), terminated, truncated, {
            "drop": drop,
            "speed": h,
            "clear": min_clear_step,
            "reason": reason,
        }


class Critic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM_V2, hidden=128, layers=2):
        super().__init__()
        blocks = []
        in_dim = obs_dim
        for _ in range(layers):
            blocks.extend([nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh()])
            in_dim = hidden
        blocks.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _np_mlp_forward(x, weights, layers=2):
    """Pure-NumPy forward pass matching LayerNorm+Tanh MLP (zero PyTorch in workers)."""
    h = x
    for i in range(layers):
        # Linear: net.{3*i}
        w = weights[f"net.{3*i}.weight"]
        b = weights[f"net.{3*i}.bias"]
        h = h @ w.T + b
        # LayerNorm: net.{3*i + 1}
        gw = weights[f"net.{3*i + 1}.weight"]
        gb = weights[f"net.{3*i + 1}.bias"]
        mean = h.mean(axis=-1, keepdims=True)
        var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
        h = (h - mean) / np.sqrt(var + 1e-5) * gw + gb
        h = np.tanh(h)
    return h


def _np_actor(x, weights, layers=2):
    h = _np_mlp_forward(x, weights, layers=layers)
    mu = h @ weights["mean.weight"].T + weights["mean.bias"]
    std = np.exp(np.clip(weights["log_std"], -2.5, 0.5))
    return mu, std


def _np_critic(x, weights, layers=2):
    h = _np_mlp_forward(x, weights, layers=layers)
    idx = 3 * layers
    return float((h @ weights[f"net.{idx}.weight"].T + weights[f"net.{idx}.bias"])[0])


def _worker_init():
    global _env
    p_phys = Plane(dt=0.002, grip=1.0)
    mj_model = world(_g_ground, p_phys, body(p_phys))
    _env = MuJoCoSkiEnv(_g_site, _g_ground, mj_model, **_g_env_kwargs)


def _collect_worker(args):
    actor_np, actor_cfg, critic_np, critic_cfg, steps_target, seed = args
    rng = np.random.default_rng(seed)
    a_layers = actor_cfg["layers"]
    c_layers = critic_cfg["layers"]
    log_2pi = float(np.log(2.0 * np.pi))

    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, next_val_buf = (
        [], [], [], [], [], [], []
    )
    ep_drops, ep_lens, ep_hits, ep_stops, ep_speeds = [], [], 0, 0, []

    collected = 0
    while collected < steps_target:
        idx = int(rng.integers(0, len(_g_starts)))
        _, start = _g_starts[idx]
        obs = _env.reset(start, rng=rng, jitter=True)
        ep_drop = 0.0
        ep_len = 0
        while collected < steps_target:
            mu, std = _np_actor(obs, actor_np, layers=a_layers)
            noise = rng.standard_normal(2).astype(np.float32)
            act = (mu + std * noise).astype(np.float32)
            logp = float(
                -0.5 * np.sum(((act - mu) / std) ** 2 + 2.0 * np.log(std) + log_2pi)
            )
            val = _np_critic(obs, critic_np, layers=c_layers)
            next_obs, rew, term, trunc, info = _env.step(act)
            ep_drop += info["drop"]
            ep_len += 1
            ep_speeds.append(info["speed"])

            obs_buf.append(obs)
            act_buf.append(act)
            logp_buf.append(logp)
            rew_buf.append(rew)
            val_buf.append(val)
            done = term or trunc or (collected + 1 >= steps_target)
            done_buf.append(float(done))
            if term:
                next_val_buf.append(0.0)
            elif done:
                next_val_buf.append(_np_critic(next_obs, critic_np, layers=c_layers))
            else:
                next_val_buf.append(0.0)

            collected += 1
            obs = next_obs
            if term or trunc:
                ep_drops.append(ep_drop)
                ep_lens.append(ep_len)
                if info["reason"] == "hit":
                    ep_hits += 1
                elif info["reason"] == "stop":
                    ep_stops += 1
                break

    # Compute GAE inside worker cleanly
    n = len(rew_buf)
    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    gamma, lam = 0.99, 0.95
    gae = 0.0
    for t in reversed(range(n)):
        if done_buf[t] > 0.5:
            next_v = next_val_buf[t]
            gae = 0.0
        else:
            next_v = val_buf[t + 1]
        delta = rew_buf[t] + gamma * next_v - val_buf[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
        ret[t] = gae + val_buf[t]

    return {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "act": np.asarray(act_buf, dtype=np.float32),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "adv": adv,
        "ret": ret,
        "rew_mean": float(np.mean(rew_buf)),
        "ep_drops": ep_drops,
        "ep_lens": ep_lens,
        "ep_hits": ep_hits,
        "ep_stops": ep_stops,
        "speed_mean": float(np.mean(ep_speeds)) if ep_speeds else 0.0,
    }


def _eval_worker_short(args):
    actor_np, actor_cfg, jobs = args
    a_layers = actor_cfg["layers"]
    results = []
    for key, start in jobs:
        obs = _env.reset(start, jitter=False)
        hit = False
        stopped = False
        steps = 0
        speeds = []
        # 30s = 150 steps at 5 Hz
        for _ in range(150):
            act, _ = _np_actor(obs, actor_np, layers=a_layers)
            obs, _, term, trunc, info = _env.step(act)
            steps += 1
            speeds.append(info["speed"])
            if info["reason"] == "hit":
                hit = True
                break
            if info["reason"] == "stop":
                stopped = True
                break
            if trunc:
                break
        complete = (steps >= 150) and not hit and not stopped
        results.append((key, complete, complete and not hit, float(np.mean(speeds))))
    return results


def train_ppo(
    bc_path,
    out_dir,
    *,
    kl_coef=0.04,
    sym_coef=0.15,
    iterations=100,
    critic_warmup=5,
    steps_per_worker=500,
    workers=5,
    lr_actor=3e-4,
    lr_critic=1e-3,
    ppo_epochs=6,
    minibatch=256,
    clip_eps=0.2,
    ent_coef=0.002,
    max_seconds=45.0,
    seed=SEED,
    eval_every=20,
    progress_coef=0.35,
    clear_coef=0.05,
    clear_margin=7.0,
    trail_coef=0.04,
    speed_coef=0.08,
    smooth_coef=0.03,
    hit_penalty=12.0,
    stop_penalty=6.0,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Single-threaded CPU in parent + workers avoids OpenMP/CUDA fork deadlocks.
    torch.set_num_threads(1)
    device = "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    bc_actor, bc_meta = load_actor(bc_path)
    actor = copy.deepcopy(bc_actor).to(device)
    bc_ref = copy.deepcopy(bc_actor).to(device).eval()
    for p in bc_ref.parameters():
        p.requires_grad_(False)
    critic = Critic(obs_dim=actor.obs_dim, hidden=128, layers=2).to(device)

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic)

    site = Site()
    margin = 50
    ground = Terrain(
        site.g.z[margin:-margin, margin:-margin],
        site.g.west + margin,
        site.g.north - margin,
    )
    starts = train_starts(site)
    # Include TRAIN-date upper-mountain launches that fall safely inside the terrain grid
    # (3x weight so upper terrain is well-represented), keeping VALIDATION 100% excluded.
    west, south, east, north_edge = BOUNDS
    for key, st in descent_launches():
        x, y = st[1], st[2]
        if (
            key[:10] in TRAIN
            and west + 90 < x < east - 90
            and south + 90 < y < north_edge - 90
            and np.isfinite(ground.height(x, y))
        ):
            r = int(np.floor(site.g.north - y))
            c = int(np.floor(x - site.g.west))
            if site.mask[r, c] < 2:
                for _ in range(3):
                    starts.append((f"top-{key}", st))
    print(f"[RL] Loaded {len(starts)} TRAIN-only starts on Cypress (kl={kl_coef}, iters={iterations}, warmup={critic_warmup})", flush=True)

    env_kwargs = dict(
        max_seconds=max_seconds,
        progress_coef=progress_coef,
        clear_coef=clear_coef,
        clear_margin=clear_margin,
        trail_coef=trail_coef,
        speed_coef=speed_coef,
        smooth_coef=smooth_coef,
        hit_penalty=hit_penalty,
        stop_penalty=stop_penalty,
    )
    short_data = dict(short_launches())
    val_short_jobs = [(key, item["gps"][0]) for key, item in short_data.items()]
    descent_manifest = json.loads((ROOT / "descent/manifest.json").read_text())
    descent_starts_map = dict(descent_launches())

    history = []
    best_score = -1e9
    best_path = out_dir / "best_actor.pt"

    global _g_site, _g_ground, _g_starts, _g_env_kwargs
    _g_site, _g_ground, _g_starts, _g_env_kwargs = (
        site,
        ground,
        starts,
        env_kwargs,
    )

    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_worker_init) as pool:
        t_start = time.perf_counter()
        for it in range(1, iterations + 1):
            frac = 1.0 - (it - 1) / max(1, iterations)
            for pg in opt_actor.param_groups:
                pg["lr"] = lr_actor * (0.15 + 0.85 * frac)
            for pg in opt_critic.param_groups:
                pg["lr"] = lr_critic * (0.15 + 0.85 * frac)
            a_state = {k: v.detach().cpu().numpy().copy() for k, v in actor.state_dict().items()}
            c_state = {k: v.detach().cpu().numpy().copy() for k, v in critic.state_dict().items()}
            jobs = [
                (
                    a_state,
                    actor.config(),
                    c_state,
                    {"obs_dim": actor.obs_dim, "hidden": 128, "layers": 2},
                    steps_per_worker,
                    seed * 1000 + it * 31 + w,
                )
                for w in range(workers)
            ]
            chunks = pool.map(_collect_worker, jobs)

            obs = torch.from_numpy(np.concatenate([c["obs"] for c in chunks])).to(device)
            act = torch.from_numpy(np.concatenate([c["act"] for c in chunks])).to(device)
            old_logp = torch.from_numpy(np.concatenate([c["logp"] for c in chunks])).to(device)
            adv = torch.from_numpy(np.concatenate([c["adv"] for c in chunks])).to(device)
            ret = torch.from_numpy(np.concatenate([c["ret"] for c in chunks])).to(device)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            n = len(obs)
            kl_vals, pol_losses, val_losses, ent_vals = [], [], [], []
            actor.train()
            critic.train()
            update_actor = it > critic_warmup
            for _ in range(ppo_epochs):
                perm = torch.randperm(n, device=device)
                for mb in perm.split(minibatch):
                    if update_actor:
                        dist = actor.dist(obs[mb])
                        logp = dist.log_prob(act[mb]).sum(dim=-1)
                        ratio = torch.exp(logp - old_logp[mb])
                        surr1 = ratio * adv[mb]
                        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[mb]
                        pol_loss = -torch.min(surr1, surr2).mean()

                        with torch.no_grad():
                            ref_dist = bc_ref.dist(obs[mb])
                        kl = torch.distributions.kl_divergence(dist, ref_dist).sum(dim=-1).mean()
                        ent = dist.entropy().sum(dim=-1).mean()
                        sym_loss = (
                            (actor(mirror_obs(obs[mb])) - mirror_actions(dist.loc)).pow(2).mean()
                            if sym_coef > 0
                            else torch.zeros((), device=device)
                        )

                        loss_a = pol_loss + kl_coef * kl + sym_coef * sym_loss - ent_coef * ent
                        opt_actor.zero_grad()
                        loss_a.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                        opt_actor.step()
                        kl_vals.append(float(kl.item()))
                        pol_losses.append(float(pol_loss.item()))
                        ent_vals.append(float(ent.item()))

                    v_pred = critic(obs[mb])
                    loss_c = 0.5 * (v_pred - ret[mb]).pow(2).mean()
                    opt_critic.zero_grad()
                    loss_c.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    opt_critic.step()
                    val_losses.append(float(loss_c.item()))

            ep_drops = [d for c in chunks for d in c["ep_drops"]]
            ep_lens = [l for c in chunks for l in c["ep_lens"]]
            hits = sum(c["ep_hits"] for c in chunks)
            stops = sum(c["ep_stops"] for c in chunks)
            total_eps = max(1, len(ep_lens))
            rec = {
                "iter": it,
                "steps": it * n,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "rew_mean": float(np.mean([c["rew_mean"] for c in chunks])),
                "ep_len_s": float(np.mean(ep_lens) * 0.2) if ep_lens else 0.0,
                "ep_drop_m": float(np.mean(ep_drops)) if ep_drops else 0.0,
                "hit_rate": hits / total_eps,
                "stop_rate": stops / total_eps,
                "speed_mean": float(np.mean([c["speed_mean"] for c in chunks])),
                "kl_bc": float(np.mean(kl_vals)) if kl_vals else 0.0,
                "ent": float(np.mean(ent_vals)) if ent_vals else 0.0,
                "val_loss": float(np.mean(val_losses)),
                "std": [round(float(x), 3) for x in torch.exp(actor.log_std).detach().cpu()],
            }
            history.append(rec)
            print(
                f"it={it:02d}/{iterations} ({rec['elapsed_s']:5.1f}s) "
                f"rew={rec['rew_mean']:+.3f} len={rec['ep_len_s']:4.1f}s "
                f"drop={rec['ep_drop_m']:5.1f}m hit={rec['hit_rate']*100:4.1f}% "
                f"stop={rec['stop_rate']*100:4.1f}% sp={rec['speed_mean']:4.1f} "
                f"kl={rec['kl_bc']:.3f} vl={rec['val_loss']:.2f} std={rec['std']}",
                flush=True,
            )

            if it % eval_every == 0 or it == iterations:
                meta = dict(bc_meta, rl=True, kl_coef=kl_coef, iter=it, seed=seed)
                a_np = {k: v.detach().cpu().numpy().copy() for k, v in actor.state_dict().items()}
                save_actor(out_dir / f"actor_it{it:03d}.pt", copy.deepcopy(actor).cpu().eval(), meta)
                # Training-only checkpoint selection score (never select on VALIDATION)
                if update_actor:
                    train_score = rec["rew_mean"] - 0.5 * rec["hit_rate"] - 0.5 * rec["stop_rate"]
                    if train_score >= best_score:
                        best_score = train_score
                        save_actor(best_path, copy.deepcopy(actor).cpu().eval(), meta)
                # Zero-extra-RAM in-pool diagnostic on 26 held-out VALIDATION starts
                splits = [val_short_jobs[i::workers] for i in range(workers)]
                ev_res = [
                    r
                    for chunk in pool.map(
                        _eval_worker_short,
                        [(a_np, actor.config(), sp) for sp in splits if sp],
                    )
                    for r in chunk
                ]
                clear_26 = sum(r[2] for r in ev_res)
                comp_26 = sum(r[1] for r in ev_res)
                sp_26 = float(np.mean([r[3] for r in ev_res]))
                rec["val_pure_clear"] = clear_26 * 4
                rec["val_pure_complete"] = comp_26 * 4
                rec["val_speed"] = sp_26
                print(
                    f"  [VAL diag pure_nn it={it}] clear={clear_26}/26 ({clear_26*4}/104) "
                    f"complete={comp_26}/26 speed={sp_26:.2f}",
                    flush=True,
                )

    save_actor(
        out_dir / "final_actor.pt",
        actor.cpu().eval(),
        dict(bc_meta, rl=True, kl_coef=kl_coef, iter=iterations, seed=seed),
    )

    # Full standardized evaluation (104 short + 24 full descents) on final checkpoint
    final_actor, final_meta = load_actor(out_dir / "final_actor.pt")
    final_evals = {}
    for mode_name, extra in (
        ("pure_nn", dict(use_guard=False)),
        ("guarded_4m", dict(use_guard=True, guard_clearance=4.0)),
    ):
        ev = evaluate_actor(
            site,
            final_actor,
            short_data=short_data,
            descent_manifest=descent_manifest,
            descent_starts=descent_starts_map,
            run_descents=True,
            workers=workers,
            feature_mode=final_meta["feature_mode"],
            cadence_ticks=1,
            stochastic=False,
            **extra,
        )
        final_evals[mode_name] = ev
        bm = ev["descents"]["Black Mountain"]["arrived"]
        bm_base = ev["descents"]["Black Mountain"].get("clear_to_base", 0)
        bm_clr = ev["descents"]["Black Mountain"]["clear_arrived"]
        st = ev["descents"]["Strachan"]["arrived"]
        st_clr = ev["descents"]["Strachan"]["clear_arrived"]
        sp = ev["simulated_style"]
        print(
            f"[FINAL {mode_name}] clear={ev['all']['clear']}/104 "
            f"complete={ev['all']['complete']}/104 "
            f"overrides={ev['all']['overrides']}/{ev['all']['ticks']} "
            f"BM={bm}/12(base_clr={bm_base},coast_clr={bm_clr}) Strachan={st}/12(clr={st_clr}) "
            f"speed={sp['speed_mps'] or 0:.2f} rad={sp['radius_m'] or 0:.1f}m",
            flush=True,
        )

    report = {
        "bc_path": str(bc_path),
        "kl_coef": kl_coef,
        "iterations": iterations,
        "critic_warmup": critic_warmup,
        "seed": seed,
        "final_meta": final_meta,
        "history": history,
        "evals": final_evals,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bc", required=True, help="Path to BC actor.pt checkpoint")
    parser.add_argument("--kl", type=float, default=0.04)
    parser.add_argument("--sym", type=float, default=0.15)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps-per-worker", type=int, default=500)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--lr-actor", type=float, default=3e-4)
    parser.add_argument("--ent", type=float, default=0.002)
    parser.add_argument("--max-seconds", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--hit-penalty", type=float, default=12.0)
    parser.add_argument("--stop-penalty", type=float, default=6.0)
    parser.add_argument("--clear-coef", type=float, default=0.05)
    parser.add_argument("--clear-margin", type=float, default=7.0)
    args = parser.parse_args()
    train_ppo(
        Path(args.bc),
        OUT / args.name,
        kl_coef=args.kl,
        sym_coef=args.sym,
        iterations=args.iters,
        critic_warmup=args.warmup,
        steps_per_worker=args.steps_per_worker,
        workers=args.workers,
        lr_actor=args.lr_actor,
        ent_coef=args.ent,
        max_seconds=args.max_seconds,
        seed=args.seed,
        eval_every=args.eval_every,
        hit_penalty=args.hit_penalty,
        stop_penalty=args.stop_penalty,
        clear_coef=args.clear_coef,
        clear_margin=args.clear_margin,
    )


if __name__ == "__main__":
    main()
