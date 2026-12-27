"""Offline lateral and longitudinal demand on measured Cypress intervals. No model fitting."""

import csv
import json
from pathlib import Path
from collections import Counter
from statistics import median
import numpy as np
from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from local_paths import ARTIFACTS
from .resistance import longitudinal


def gradient(z, row, col, radius):
    patch = z[row - radius : row + radius + 1, col - radius : col + radius + 1]
    n = 2 * radius + 1
    if patch.shape != (n, n) or not np.isfinite(patch).all():
        return None
    # Least squares plane on a centered, complete, north-up 1 m grid.
    x = np.arange(-radius, radius + 1)
    return np.array([patch.mean(0) @ x, -patch.mean(1) @ x]) / (x @ x)


def demand(uv, slope, dt):
    """Horizontal endpoint velocities in grid axes, local dz/dx and dz/dy."""
    uv = np.asarray(uv, dtype=float)
    v = np.column_stack((uv, uv @ slope))
    normal = np.array([-slope[0], -slope[1], 1.0])
    normal /= np.linalg.norm(normal)
    heading = v / np.linalg.norm(v, axis=1)[:, None]
    mid = heading.sum(axis=0)
    if np.linalg.norm(mid) < 1e-8:
        raise ValueError("Opposing directions")
    left = np.cross(normal, mid / np.linalg.norm(mid))
    acc = (v[1] - v[0]) @ left / dt
    gravity = -9.81 * left[2]
    return acc, gravity, (acc - gravity) / (9.81 * normal[2])


def analyse(db, src):
    from pyproj import Transformer

    if (
        src.crs.to_epsg() != 3157
        or src.transform.a != 1
        or src.transform.e != -1
        or src.transform.b
        or src.transform.d
    ):
        raise ValueError("Expected north-up EPSG:3157 metre DEM")
    z = src.read(1, masked=True).astype(float).filled(np.nan)
    project = Transformer.from_crs(4326, 3157, always_xy=True)
    counts = Counter()
    results = []
    for run in db.execute(
        "select * from runs where split='train' and resort='Cypress Mountain' order by day,run_number"
    ):
        rid = run["run_id"]
        fixes = {}
        for r in db.execute(
            "select * from assessed where run_id=? and observed and eligible", (rid,)
        ):
            lon, lat = r["lon"], r["lat"]
            xy = np.array(project.transform(lon, lat))
            i, j = src.index(*xy)
            if not (
                0 <= i < z.shape[0] and 0 <= j < z.shape[1] and np.isfinite(z[i, j])
            ):
                continue
            north = np.array(project.transform(lon, lat + 1e-5)) - xy
            nx, ny = north / np.linalg.norm(north)
            vel = np.array([[ny, nx], [-nx, ny]]) @ [r["east_mps"], r["north_mps"]]
            fixes[r["seq"]] = (xy, vel, r["altitude_m"] - z[i, j])
        offset = median(v[2] for v in fixes.values()) if fixes else None
        for a, b in quality_windows(db, rid, size=2):
            counts["pairs"] += 1
            if not all(r["seq"] in fixes for r in (a, b)):
                counts["no_ground"] += 1
                continue
            x, u, h = fixes[a["seq"]]
            y, v, k = fixes[b["seq"]]
            dt = b["time_s"] - a["time_s"]
            i, j = src.index(*((x + y) / 2))
            rec = dict(
                day=run["day"],
                run=run["run_number"],
                run_id=rid,
                seq=a["seq"],
                dt=dt,
                offset_m=offset,
                residual_m=max(abs(h - offset), abs(k - offset)),
                mismatch_mps=np.linalg.norm((y - x) / dt - (u + v) / 2),
                speed_mps=(a["speed_mps"] + b["speed_mps"]) / 2,
            )
            for radius in (5, 10, 20):
                g = gradient(z, i, j, radius)
                if g is None:
                    break
                acc, grav, ratio = demand([u, v], g, dt)
                rec[f"ratio_{radius}"] = ratio
                for key, value in longitudinal([u, v], g, dt, ratio).items():
                    rec[f"{key}_{radius}"] = value
                if radius == 10:
                    rec.update(
                        lateral_mps2=acc,
                        gravity_mps2=grav,
                        edge_mps2=acc - grav,
                        slope_deg=np.degrees(np.arctan(np.linalg.norm(g))),
                    )
            else:
                results.append(rec)
                continue
            counts["incomplete_patch"] += 1
    return counts, results


if __name__ == "__main__":
    import rasterio

    with (
        connect(FROZEN) as db,
        rasterio.open(ARTIFACTS / "terrain/cypress/pilot.tif") as src,
    ):
        counts, rows = analyse(db, src)
    folder = ARTIFACTS / "physics"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "cypress.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    chart = [
        [
            [r[f"{key}_{radius}"] for key in ("ratio", "normal", "total", "drag")]
            for radius in (5, 10, 20)
        ]
        + [bool(r["residual_m"] <= 5 and r["mismatch_mps"] <= 3.0)]
        for r in rows
    ]
    (folder / "demand.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__ROWS__", json.dumps(chart, allow_nan=False))
    )
    print(counts)
    for name, rs in [
        ("covered", rows),
        (
            "sensitivity",
            [r for r in rows if r["residual_m"] <= 5 and r["mismatch_mps"] <= 3],
        ),
    ]:
        print(
            name,
            len(rs),
            len(set(r["run_id"] for r in rs)),
            len(set(r["day"] for r in rs)),
        )
        for key in (
            "residual_m",
            "mismatch_mps",
            "ratio_5",
            "ratio_10",
            "ratio_20",
            "edge_mps2",
        ):
            print(key, np.percentile([abs(r[key]) for r in rs], [50, 90, 95, 99, 100]))
        for radius in (5, 10, 20):
            combined = np.array([r[f"combined_{radius}"] for r in rs])
            print(
                radius,
                "combined p50/95/99/max",
                np.percentile(combined, [50, 95, 99, 100]),
                "above 1",
                sum(combined > 1),
            )
        for key in ("total_10", "glide_10", "drag_10", "residual_10"):
            x = np.array([r[key] for r in rs])
            print(key, "median", np.median(x), "negative", sum(x < 0))
