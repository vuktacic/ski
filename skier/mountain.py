"""MuJoCo heightfield test on a surveyed Cypress patch. All lengths in metres."""

import json
from dataclasses import replace
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from terrain import NODATA, ORIGIN, OUT
from terrain.surface import Terrain

from .plane import Plane, forces

BOUNDS = (156, -365, 448, -218)
R = 0.45


def recorded():
    from dataset.loader import connect
    from dataset.quality import FROZEN

    with connect(FROZEN) as db:
        rows = list(
            db.execute("""SELECT * FROM assessed JOIN runs USING(run_id)
        WHERE resort='Cypress Mountain' AND day='2025-01-18' AND run_number=6
        AND seq BETWEEN 124 AND 144 AND observed AND eligible ORDER BY seq""")
        )
    if len(rows) != 21 or len({r["run_id"] for r in rows}) != 1:
        raise ValueError("Expected the measured Cypress pilot segment")
    return project_fixes(rows)


def project_fixes(rows):
    from pyproj import Transformer

    project = Transformer.from_crs(4326, 3157, always_xy=True)
    gps = []
    for r in rows:
        xy = np.array(project.transform(r["lon"], r["lat"]))
        nx, ny = np.array(project.transform(r["lon"], r["lat"] + 1e-5)) - xy
        az = radians(r["bearing_deg"]) + atan2(nx, ny)
        gps.append(
            [
                r["time_s"] - rows[0]["time_s"],
                *(xy - ORIGIN),
                r["speed_mps"] * sin(az),
                r["speed_mps"] * cos(az),
            ]
        )
    return np.array(gps)


def surface(ground, bounds=BOUNDS, sigma=8):
    w, s, e, n = bounds
    pad = int(np.ceil(4 * sigma))
    h, _, _ = ground.patch(w - pad, s - pad, e + pad, n + pad)
    if pad:
        h = gaussian_filter(h.astype(float), sigma)[pad:-pad, pad:-pad]
    return Terrain(h[::-1], w, n)


def world(ground, p, body=None):
    if ground.cell != 1 or not np.isfinite(ground.z).all():
        raise ValueError("Need complete 1 m ground")
    h = ground.z[::-1]
    ny, nx = h.shape
    span = max(float(np.ptp(h)), 0.01)
    low = float(h.min())
    if body is None:
        body = f"""<body><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
    <geom type="sphere" size="{R}" mass="{p.mass}"/></body>"""
    model = mj.MjModel.from_xml_string(f"""<mujoco>
    <option timestep="{p.dt}" gravity="0 0 -9.81" integrator="Euler"/>
    <asset><hfield name="snow" nrow="{ny}" ncol="{nx}" size="{(nx - 1) / 2} {(ny - 1) / 2} {span} 1"/></asset>
    <default><geom condim="1" solref="0.03 1" solimp=".85 .95 .01"/></default>
    <worldbody><geom type="hfield" hfield="snow" pos="{ground.west + nx / 2} {ground.north - ny / 2} {low}"/>
    {body}</worldbody></mujoco>""")
    model.hfield_data[:] = ((h - low) / span).ravel()
    return model


def steer(clearance, col, row, azimuth):
    """Score 41 straight sight lines by clearance and departure from compass goal."""
    delta = np.linspace(-50, 50, 41)
    angles = np.radians(azimuth + delta)
    dist = np.arange(4, 37)
    ix = np.floor(col + np.sin(angles[:, None]) * dist).astype(int)
    iy = np.floor(row - np.cos(angles[:, None]) * dist).astype(int)
    inside = (
        (ix >= 0) & (iy >= 0) & (ix < clearance.shape[1]) & (iy < clearance.shape[0])
    )
    space = np.zeros(ix.shape)
    space[inside] = clearance[iy[inside], ix[inside]]
    cost = np.mean(np.maximum(0, 12 - space) ** 2, axis=1) + 0.012 * delta**2
    return angles[np.argmin(cost)]


def simulate(
    ground, start, duration=20, azimuth=250, dt=0.002, clearance=None, planner=None
):
    p = Plane(grip=1, dt=dt)
    m = world(ground, p)
    d = mj.MjData(m)
    _, x, y, vx, vy = start
    n = ground.normal(x, y)
    d.qpos[:] = [x, y, ground.height(x, y) + R / n[2]]
    d.qvel[:] = [vx, vy, -(vx * n[0] + vy * n[1]) / n[2]]
    frames = []
    off = deep = gap = longest = 0
    target = radians(azimuth)
    steps = round(duration / dt)
    for i in range(steps + 1):
        x, y, z = d.qpos
        if not (
            ground.west + 2 < x < ground.west + ground.z.shape[1] - 2
            and ground.north - ground.z.shape[0] + 2 < y < ground.north - 2
        ):
            break
        mj.mj_step1(m, d)
        n = ground.normal(x, y)
        # Orthonormal tangent frame. Keep world velocity when the frame rotates.
        steep = hypot(*n[:2])
        side = (
            np.array([-n[1], n[0], 0]) / steep if steep else np.array([0.0, 1.0, 0.0])
        )
        down = np.cross(side, n)
        u, v = d.qvel @ down, d.qvel @ side
        speed = hypot(u, v)
        p = replace(p, slope_deg=degrees(atan2(steep, n[2])))
        if planner is not None:
            if i % round(0.2 / dt) == 0:
                k, brake = planner(
                    x - ground.west, ground.north - y, *d.qvel[:2], speed, p
                )
        else:
            if clearance is not None and i % round(0.2 / dt) == 0:
                target = steer(clearance, x - ground.west, ground.north - y, azimuth)
            err = atan2(d.qvel[0], d.qvel[1]) - target
            k = 1.4 * atan2(sin(err), cos(err)) / max(speed, 2)
            brake = np.clip((speed - 12) * 0.18, 0, 0.8)
        f = forces(p, (u, v), k, brake)
        # Tangential forces require contact. Drag also acts in flight.
        if d.ncon:
            d.qfrc_applied[:] = f.x * down + f.y * side
            deep = max(deep, -min(c.dist for c in d.contact))
            gap = 0
        else:
            d.qfrc_applied[:] = -0.5 * p.rho * p.cda * np.linalg.norm(d.qvel) * d.qvel
            gap += dt
            longest = max(longest, gap)
            off += dt
        if i % round(0.05 / dt) == 0:
            frames.append(
                [
                    i * dt,
                    x,
                    y,
                    z,
                    *d.qvel[:2],
                    p.slope_deg,
                    float(brake) if d.ncon else 0,
                ]
            )
        if i < steps:
            mj.mj_step2(m, d)
    return np.array(frames), {
        "air_s": off,
        "longest_air_s": longest,
        "penetration_m": deep,
    }


def report():
    import rasterio
    from rasterio.windows import from_bounds

    from local_paths import ARTIFACTS

    gps = recorded()
    ground = surface(Terrain.load())
    with rasterio.open(OUT / "canopy_height.tif") as src:
        canopy = src.read(
            1,
            window=from_bounds(
                *(np.array(BOUNDS) + np.tile(ORIGIN, 2)), transform=src.transform
            ),
        )

    def overlaps(xy):
        values = canopy[
            np.floor(ground.north - xy[:, 1]).astype(int),
            np.floor(xy[:, 0] - ground.west).astype(int),
        ]
        return (values > 2).astype(int)

    modes = []
    clearance = distance_transform_edt((canopy <= 2) & (canopy != NODATA))
    for grid in (clearance, None):
        frames, stats = simulate(ground, gps[0], clearance=grid)
        if frames[-1, 0] < 20:
            raise RuntimeError("Left test patch")
        hits = overlaps(frames[:, 1:3])
        sample = np.column_stack(
            [np.interp(gps[:, 0], frames[:, 0], frames[:, i]) for i in (1, 2)]
        )
        error = np.linalg.norm(gps[:, 1:3] - sample, axis=1)
        stats.update(
            final_m=error[-1],
            peak_m=error.max(),
            drop_m=frames[0, 3] - frames[-1, 3],
            canopy_samples=int(hits.sum()),
            gps_canopy_samples=int(overlaps(gps[:, 1:3]).sum()),
        )
        print(stats)
        modes.append(
            {
                "stats": stats,
                "frames": np.column_stack((frames, hits)).round(5).tolist(),
            }
        )
    folder = ARTIFACTS / "physics"
    folder.mkdir(exist_ok=True, parents=True)
    data = {
        "modes": modes,
        "bounds": BOUNDS,
        "gps": gps.round(5).tolist(),
        "height": ground.z.round(1).tolist(),
        "cover": np.where(canopy == NODATA, 2, canopy > 2).astype(int).tolist(),
    }
    payload = json.dumps(data, allow_nan=False)
    (folder / "mountain.json").write_text(payload)
    (folder / "mountain.html").write_text(
        Path(__file__).with_suffix(".in").read_text().replace("__DATA__", payload)
    )


if __name__ == "__main__":
    report()
