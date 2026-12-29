"""Re-simulate a v2 policy descent at 500 Hz and save it for filming.

python -m skier.policy_trace ppo_v2_kl001_s2028 guarded_4m 2024-03-17-10-2037

The rerun must reproduce the descent scores saved in the policy's report.json.
"""

import argparse
import json

import numpy as np
import torch
from scipy.interpolate import interp1d

from terrain.surface import Terrain

from .bc import load_actor
from .descent import DURATION, arrival_time, launches
from .free import RAYS, ROOT, Site, angle
from .policy_v2 import MAX_RAY, ContinuousPolicy
from .rl import OUT
from .skis import simulate

MODES = {
    "pure_nn": dict(use_guard=False),
    "guarded_4m": dict(use_guard=True, guard_clearance=4.0),
}
FPS = 60
RAY_EVERY = 10  # control ticks


class Traced(ContinuousPolicy):
    """Records what the network saw and where its steering pointed, without changing either."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.rays, self.projection, self.ticks = [], [], []

    def _obs(self, pos, v):
        x = super()._obs(pos, v)
        if self.tick % RAY_EVERY == 0:
            reach = np.minimum((x[7:14] + 1) * 26, MAX_RAY)
            a = angle(v) + RAYS
            self.rays.append(pos + reach[:, None] * np.column_stack([np.cos(a), np.sin(a)]))
        return x

    def __call__(self, col, row, vx, vy, speed, p):
        k, brake = super().__call__(col, row, vx, vy, speed, p)
        # Constant-speed arc of the curvature actually applied, over the next 2.1 s.
        h = float(np.hypot(vx, vy))
        t = np.arange(0.1, 2.11, 0.1)
        yaw = np.arctan2(vy, vx) + t * k * speed
        steps = 0.1 * h * np.column_stack([np.cos(yaw), np.sin(yaw)])
        self.projection.append([col + self.g.west, self.g.north - row] + np.cumsum(steps, axis=0))
        return k, brake


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("trial", metavar="YYYY-MM-DD-RUN-SEED")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = OUT / args.policy
    report = json.loads((folder / "report.json").read_text())
    groups = json.loads((ROOT / "descent/manifest.json").read_text())["groups"]
    name, group = next((n, g) for n, g in groups.items() if args.trial in g["trials"])
    saved = report["evals"][args.mode]["descents"][name]["trials"][args.trial]
    actor, meta = load_actor(folder / "final_actor.pt")
    key, seed = args.trial.rsplit("-", 1)
    site, m = Site(), group["margin"]
    ground = Terrain(site.g.z[m:-m, m:-m], site.g.west + m, site.g.north - m)
    policy = Traced(site, ground, actor, int(seed), feature_mode=meta["feature_mode"], **MODES[args.mode])
    print("simulating", flush=True)
    f, _ = simulate(ground, dict(launches())[key], policy, duration=DURATION, keep_stops=True, dense=True)

    coarse = f[::25]
    guards = [i for i in policy.interventions if i * 4 < len(coarse) - 1]
    again = {
        "arrival_s": arrival_time(coarse),
        "seconds": coarse[-1, 0],
        "drop": coarse[0, 3] - coarse[-1, 3],
        "distance": np.linalg.norm(np.diff(coarse[:, 1:3], axis=0), axis=1).sum(),
        "interventions": len(guards),
    }
    for k, v in again.items():
        np.testing.assert_allclose(v, saved[k], rtol=0, atol=1e-9, err_msg=f"{k} differs from the report")

    t = np.arange(int(coarse[-1, 0] * FPS) + 1) / FPS
    poses = interp1d(f[:, 0], f[:, :17], axis=0)(t)
    poses[:, 0] = t
    out = folder / "film" / f"{args.trial}-{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "film.npz", poses=poses, overrides=guards, rays=policy.rays, projection=policy.projection,
    )
    print(f"{out}: {len(poses)} frames, {t[-1]:.1f} s, matches the report", again)


if __name__ == "__main__":
    main()
