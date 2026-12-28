"""Cypress trail proxies and measured-start controller comparisons."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from local_paths import ARTIFACTS
from terrain import NODATA, ORIGIN, OUT
from terrain.surface import Terrain

from .avoidance import Planner
from .mountain import project_fixes, simulate, surface

ROOT = ARTIFACTS / "physics/corridors"
MAP = Path.home() / ".cache/ski-terrain/workers/osm/features.geojson"
MODES = ("canopy", "corridor")


def layers(path):
    obj = json.loads(path.read_text())
    if obj["crs"]["properties"]["name"] != "EPSG:3157":
        raise ValueError("Expected EPSG:3157")
    lines = []
    obstacles = []
    for f in obj["features"]:
        p = f["properties"]
        g = f["geometry"]
        if (
            p["class"] == "piste"
            and p["piste:type"] == "downhill"
            and g["type"] in ("LineString", "MultiLineString")
        ):
            lines.append(g)
        if p["class"] in ("water", "building", "parking") and g["type"] in (
            "Polygon",
            "MultiPolygon",
        ):
            obstacles.append(g)
    if not lines:
        raise ValueError("No downhill trails")
    return lines, obstacles


def masks(ground, canopy, lines, obstacles):
    shape = ground.z.shape

    def burn(geoms):
        if not geoms:
            return np.zeros(shape, dtype=bool)
        return rasterize(
            geoms,
            out_shape=shape,
            transform=from_origin(
                ground.west + ORIGIN[0], ground.north + ORIGIN[1], 1, 1
            ),
            all_touched=True,
            dtype="uint8",
        ).astype(bool)

    pistes = burn(lines)
    distance = (
        distance_transform_edt(~pistes) if pistes.any() else np.full(shape, np.inf)
    )
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(ground.z))))
    cover = np.isfinite(canopy) & (canopy != NODATA)
    # Codes: 0 outside assumed corridor, 1 open, 2 blocked, 3 unknown.
    mask = np.select(
        [~cover, (canopy > 2) | burn(obstacles) | (slope > 40), distance <= 20],
        [3, 2, 1],
        0,
    ).astype("uint8")
    return mask, distance, cover & (canopy <= 2)


def lookup(ground, xy):
    row = np.floor(ground.north - xy[:, 1]).astype(int)
    col = np.floor(xy[:, 0] - ground.west).astype(int)
    if np.any(
        (row < 0) | (col < 0) | (row >= ground.z.shape[0]) | (col >= ground.z.shape[1])
    ):
        raise ValueError("Coordinates outside trial patch")
    return row, col


def measured_starts():
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where split='train' and resort='Cypress Mountain' order by day,run_number"
        ):
            w = next(quality_windows(db, r["run_id"], 21), None)
            if w:
                yield r["day"], r["run_number"], w[0]["seq"], project_fixes(w)


def trial(item, avoid=False, skis=False):
    day, num, seq, gps = item
    x, y = np.round(gps[0, 1:3]).astype(int)
    bounds = (x - 330, y - 330, x + 330, y + 330)

    def region(name, pad):
        with rasterio.open(OUT / name) as src:
            box = (
                np.array(bounds) + np.tile(ORIGIN, 2) + np.array([-pad, -pad, pad, pad])
            )
            win = from_bounds(*box, transform=src.transform)
            if (
                src.crs.to_epsg() != 3157
                or win.width != 660 + 2 * pad
                or win.height != 660 + 2 * pad
            ):
                raise ValueError("Unexpected raster")
            return src.read(1, window=win, boundless=True, fill_value=NODATA)

    z = region("elevation_1m.tif", 32)
    if not np.isfinite(z).all() or (z == NODATA).any():
        return {"day": day, "run": num, "skip": "incomplete patch"}
    ground = surface(Terrain(z, x - 362, y + 362), bounds)
    mask, distance, open_ground = masks(
        ground, region("canopy_height.tif", 0), *layers(MAP)
    )
    # Same starting bearing and speed policy for both modes. No future routing hints.
    az = np.degrees(np.arctan2(*gps[0, 3:5]))
    result = {
        "day": day,
        "run": num,
        "seq": seq,
        "heading": float(az),
        "bounds": list(map(int, bounds)),
        "gps": gps.round(4).tolist(),
        "modes": {},
    }

    def score(xy):
        ix = lookup(ground, xy)
        labels = mask[ix]
        return dict(
            count=len(xy),
            blocked=int(sum(labels == 2)),
            unknown=int(sum(labels == 3)),
            **{
                f"in{width}": int(
                    np.count_nonzero((labels < 2) & (distance[ix] <= width))
                )
                for width in (10, 20, 30)
            },
        )

    result["reference"] = score(gps[:, 1:3])
    engine = simulate
    if skis:
        from .skis import simulate as engine
    if avoid or skis:
        options = {"skis" if skis else "avoid": {"planner": Planner(ground, mask)}}
    else:
        options = {
            name: {
                "azimuth": az,
                "clearance": distance_transform_edt(np.pad(allowed, 1))[1:-1, 1:-1],
            }
            for name, allowed in zip(MODES, (open_ground, mask == 1))
        }
    for name, kwargs in options.items():
        frames, stats = engine(ground, gps[0], duration=20, **kwargs)
        if skis:
            pads = frames[:, 17:].reshape(-1, 2)
            flagged = mask[lookup(ground, pads)].reshape(-1, 4) >= 2
            stats["pad_hits"] = int(np.any(flagged, axis=1).sum())
        t = frames[:, 0]
        common = gps[gps[:, 0] <= t[-1] + 1e-6]
        pos = np.column_stack(
            [np.interp(common[:, 0], t, frames[:, j]) for j in (1, 2)]
        )
        error = np.linalg.norm(common[:, 1:3] - pos, axis=1)
        stats.update(
            score(frames[:, 1:3]),
            duration=t[-1],
            peak=error.max(),
            mean=error.mean(),
            final=error[-1],
        )
        result["modes"][name] = {"stats": stats, "frames": frames.round(4).tolist()}
    # Save only the viewport around the three paths.
    xy = np.concatenate(
        [gps[:, 1:3]]
        + [np.array(v["frames"])[:, 1:3] for v in result["modes"].values()]
    )
    rr, cc = lookup(ground, xy)
    a, b = max(0, rr.min() - 30), max(0, cc.min() - 30)
    cropped = mask[a : rr.max() + 31, b : cc.max() + 31]
    result.update(
        west=int(ground.west + b),
        north=int(ground.north - a),
        grid=["".join(map(str, row)) for row in cropped],
    )
    return result


def run(avoid=False, skis=False):
    folder = ROOT.parent / "avoidance" if avoid else ROOT
    if skis:
        folder = ROOT.parent / "skis"
    folder.mkdir(exist_ok=True, parents=True)
    jobs = list(measured_starts())
    print(len(jobs), "runs", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(partial(trial, avoid=avoid, skis=skis), jobs):
            print(r["day"], r["run"], r.get("skip", "ok"), flush=True)
            (folder / f"{r['day']}-{r['run']}.json").write_text(
                json.dumps(r, allow_nan=False)
            )
    (folder / "index.json").write_text(
        json.dumps(
            {
                "source": hashlib.sha256(MAP.read_bytes()).hexdigest(),
                "files": [f"{d}-{n}.json" for d, n, *_ in jobs],
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--avoid", action="store_true")
    group.add_argument("--skis", action="store_true")
    run(**vars(parser.parse_args()))
