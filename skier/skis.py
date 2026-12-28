"""Coupled skis with a single leaning torso. All angles in radians internally."""

from math import atan2, cos, degrees, hypot, sin, sqrt, tan

import mujoco as mj
import numpy as np

from .mountain import world
from .plane import Plane

RADIUS = 0.055
HALF_STANCE = 0.20
HALF_BASE = 0.68


def body(p):
    # Two supports per ski. The base includes the lumped lower body.
    pads = "".join(
        f'<geom name="{name}{end}" type="sphere" pos="{x} {y} 0" size="{RADIUS}"/>'
        for name, y in [("left", HALF_STANCE), ("right", -HALF_STANCE)]
        for end, x in [("front", HALF_BASE), ("rear", -HALF_BASE)]
    )
    boards = "".join(
        f'<geom type="box" size=".85 .05 .015" pos="0 {y} -.035" contype="0" conaffinity="0"/>'
        for y in (HALF_STANCE, -HALF_STANCE)
    )
    return f"""<body name="pair">
    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
    <joint name="yaw" axis="0 0 1" damping="10"/>
    <joint name="pitch" axis="0 1 0" damping="45"/>
    <joint name="roll" axis="1 0 0" damping="35"/>
    <inertial pos="0 0 .27" mass="{0.65 * p.mass}" diaginertia="4 6 4"/>
    {pads}{boards}
    <body name="torso" pos="0 0 .12">
    <joint name="lean" axis="-1 0 0" damping="65" range="-50 50"/>
    <inertial pos="0 0 .69" mass="{0.35 * p.mass}" diaginertia="3 3 1"/>
    <geom type="capsule" fromto="0 0 .12 0 0 1.1" size=".14" contype="0" conaffinity="0"/>
    </body></body>"""


def angles(n, yaw):
    return atan2(n[0] * cos(yaw) + n[1] * sin(yaw), n[2]), np.arcsin(
        n[0] * sin(yaw) - n[1] * cos(yaw)
    )


def clip(x, b):
    return min(b, max(-b, x))


def simulate(
    ground,
    start,
    planner,
    duration=20,
    dt=0.002,
    grip=1,
    *,
    keep_stops=False,
    dense=False,
):
    p = Plane(dt=dt, grip=grip)
    m = world(ground, p, body(p))
    d = mj.MjData(m)
    _, x, y, vx, vy = start
    n = ground.normal(x, y)
    yaw = atan2(vy, vx)
    d.qpos[:] = [x, y, ground.height(x, y) + RADIUS / n[2], yaw, *angles(n, yaw), 0]
    d.qvel[:3] = [vx, vy, -(vx * n[0] + vy * n[1]) / n[2]]
    pads = [
        m.geom(name + end).id for name in ("left", "right") for end in ("front", "rear")
    ]
    frames = []
    off = gap = longest = deep = one = 0.0
    left_ids = {m.geom(k).id for k in ("leftfront", "leftrear")}
    steps = round(duration / dt)
    for i in range(steps + 1):
        x, y, z, yaw, pitch, roll, lean = d.qpos
        col, row = x - ground.west, ground.north - y
        if not (2 < col < ground.z.shape[1] - 2 and 2 < row < ground.z.shape[0] - 2):
            break
        mj.mj_step1(m, d)
        n = ground.normal(x, y)
        velocity = d.qvel[:3]
        tangent = velocity - n * (velocity @ n)
        speed = np.linalg.norm(tangent)
        if i % round(0.2 / dt) == 0:
            if keep_stops and frames and hypot(*velocity[:2]) < 0.5:
                break
            k, brake = planner(col, row, *velocity[:2], speed, p)
        axis = d.xmat[1].reshape(3, 3)[:, 0]
        ski = axis - n * (axis @ n)
        ski /= np.linalg.norm(ski)
        forward = tangent / speed if speed > 0.2 else ski
        left = np.cross(n, forward)
        # Desire enough lean to supply the requested centripetal acceleration,
        # including compensation for cross-slope gravity.
        load = 9.81 * n[2]
        limit = load * grip
        brake_acc = min(
            brake * limit, max(0, speed / dt - 9.81 * forward[2] - p.glide * load)
        )
        remaining = sqrt(max(0, limit**2 - brake_acc**2))
        request = clip(speed * speed * k + 9.81 * left[2], remaining)
        lean_goal = atan2(request, load)
        slip = atan2(ski @ left, ski @ forward)
        # Shared ski steering tracks travel direction. Slip resists cross-ski motion.
        lat = clip(load * tan(lean) + 3.0 * speed * sin(slip), remaining)
        target_pitch, target_roll = angles(n, yaw)
        # Stabilized attitude servo approximates active balance.
        torque = d.qfrc_applied[3:]
        torque[0] = clip(-320 * slip + 65 * (speed * k - d.qvel[3]), 180)
        torque[1] = clip(4500 * (target_pitch - pitch) - 300 * d.qvel[4], 550)
        torque[2] = clip(6500 * (target_roll - roll) - 300 * d.qvel[5], 600)
        torque[3] = clip(1800 * (lean_goal - lean) - 180 * d.qvel[6], 400)
        force = -0.5 * p.rho * p.cda * np.linalg.norm(velocity) * velocity
        contact = 0
        if d.ncon:
            for c in d.contact:
                contact |= 1 if any(g in left_ids for g in c.geom) else 2
                deep = max(deep, -c.dist)
            if contact != 3:
                one += dt
            gap = 0
            resist = min(p.glide * load + brake_acc, speed / dt)
            if speed < 0.5 and brake > 0:
                # At a stop, oppose motion in any direction, including backwards.
                # Use bounded static support instead of steering into velocity noise.
                gravity = np.array([0.0, 0.0, -9.81]) + load * n
                hold = -gravity - 25 * tangent
                hold *= min(
                    1.0,
                    (brake * limit + p.glide * load) / max(np.linalg.norm(hold), 1e-8),
                )
                force += p.mass * hold
                torque[0] = -65 * d.qvel[3]
                lat = hold @ left
            else:
                force += p.mass * (lat * left - resist * forward)
        else:
            off += dt
            gap += dt
            longest = max(longest, gap)
        d.qfrc_applied[:3] = force
        if dense or i % round(0.05 / dt) == 0:
            frames.append(
                [
                    i * dt,
                    x,
                    y,
                    z,
                    *velocity[:2],
                    degrees(atan2(hypot(*n[:2]), n[2])),
                    brake,
                    degrees(yaw),
                    degrees(lean),
                    degrees(lean_goal),
                    degrees(slip),
                    contact,
                    k,
                    lat if contact else 0,
                    degrees(roll - target_roll),
                    degrees(pitch - target_pitch),
                    *d.geom_xpos[pads, :2].ravel(),
                ]
            )
        if i < steps:
            mj.mj_step2(m, d)
    return np.array(frames), {
        "air_s": off,
        "longest_air_s": longest,
        "penetration_m": deep,
        "one_ski_s": one,
    }
