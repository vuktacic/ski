"""Scripted traverse, linked turns and stop on a synthetic plane."""

import json
from math import atan2, cos, hypot, pi, radians, sin
from pathlib import Path
from local_paths import ARTIFACTS
from .plane import Plane, Skier

DURATION = 26


def commands(t, vx, vy, p):
    speed = hypot(vx, vy)
    if t < 2:
        return 0.0, 0.0
    if t >= 21:
        return 0.0, 1.0
    # Track a heading wave with curvature feedback. One turn every 4 seconds.
    phase = (t - 2) * pi / 4
    amp = radians(48)
    target = amp * cos(phase)
    rate = -amp * pi / 4 * sin(phase)
    heading = atan2(vy, vx)
    error = atan2(sin(target - heading), cos(target - heading))
    k = (rate + 1.5 * error) / max(speed, 2)
    gx, gn = p.gravity
    passive = p.glide * gn + p.rho * p.cda * speed**2 / (2 * p.mass)
    brake = (gx * cos(heading) - passive + 1.3 * (speed - 11)) / (p.grip * gn)
    return k, min(0.75, max(0.0, brake))


def simulate(grip, dt=0.002):
    p = Plane(grip=grip, dt=dt)
    sim = Skier(p, (0, 12))
    frames = []
    for i in range(round(DURATION / dt) + 1):
        t = i * dt
        x, y = sim.data.qpos.copy()
        vx, vy = sim.data.qvel.copy()
        k, b = commands(t, vx, vy, p)
        f = sim.step(k, b)
        if i % round(0.04 / dt) == 0:
            used = hypot(f.lateral, f.brake) / (p.mass * p.gravity[1] * grip)
            frames.append([round(float(a), 5) for a in (t, x, y, vx, vy, k, b, used)])
    return frames


if __name__ == "__main__":
    folder = ARTIFACTS / "physics"
    folder.mkdir(exist_ok=True, parents=True)
    runs = [simulate(g) for g in (1.0, 0.6)]
    for frames in runs:
        print(
            frames[-1],
            next(r[0] for r in frames if hypot(*r[3:5]) < 0.01),
            sum(r[-1] > 0.999 for r in frames),
            min(r[2] for r in frames),
            max(r[2] for r in frames),
        )
    (folder / "replay.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__RUNS__", json.dumps(runs))
    )
