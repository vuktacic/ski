"""Merge the surveys into the environment rasters. Run: python -m terrain.build

Priority: Metro Vancouver 2022, Metro Vancouver watersheds 2024, NRCan HRDEM 2018.
A lower-priority survey only fills cells the higher one lacks, with a short blend
where both exist. Cells no survey covers stay nodata.
"""

import json

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, label, map_coordinates

from terrain import BOUNDS, CACHE, EPSG, NODATA, ORIGIN, OUT, SOURCES
from terrain.raster import read, write

FEATHER = 20.0  # metres of blending inside the higher-priority survey
EDGE_TRIM = 60  # metres dropped at NRCan's outer edge: stretched triangles, not ground returns
# Measured by align(): metres that each survey sits east/north of Metro Vancouver 2022.
# Both are close to the local ITRF minus NAD83(CSRS) vector (about -1.5, +0.3), so one side
# mislabels its frame. Nothing here proves which. Relative alignment is good to ~0.1 m,
# absolute horizontal position only to ~1.6 m.
NRCAN_OFFSET = (-1.32, 0.28)
WATERSHED_OFFSET = (-1.59, 0.03)


def geoid(name, east, north):
    """Geoid height in metres at EPSG:3157 positions, from the NRCan grid PROJ distributes."""
    lon, lat = Transformer.from_crs(EPSG, 4617, always_xy=True).transform(east, north)
    with rasterio.open(CACHE / name) as src:
        lon = lon + (360 if src.bounds.left >= 0 else 0)
        w = rasterio.windows.from_bounds(
            lon.min() - 1, lat.min() - 1, lon.max() + 1, lat.max() + 1, src.transform
        ).round_offsets().round_lengths()
        n, t = src.read(1, window=w).astype(float) * src.scales[0], src.window_transform(w)
        if src.scales[0] == 1 and abs(n).max() > 1000:
            raise ValueError(f"{name}: millimetres without a scale factor")
    x = t.c + (np.arange(n.shape[1]) + 0.5) * t.a
    y = t.f + (np.arange(n.shape[0]) + 0.5) * t.e
    return RegularGridInterpolator((y[::-1], x), n[::-1])((lat, lon))


def cgvd28_to_2013(shape):
    """Per-cell height to add: H2013 = H28 + N(HT2) - N(CGG2013a). Smooth, so sampled at 100 m."""
    west, south, east, north = BOUNDS
    x, y = np.arange(west, east + 1, 100.0), np.arange(north, south - 1, -100.0)
    xx, yy = np.meshgrid(x, y)
    d = geoid("ca_nrc_HT2_2010v70.tif", xx, yy) - geoid("ca_nrc_CGG2013an83.tif", xx, yy)
    rows, cols = (np.arange(n) + 0.5 for n in shape)
    r, c = np.meshgrid(rows / 100, cols / 100, indexing="ij")
    return map_coordinates(d, [r, c], order=1).astype(np.float32)


def blank(z):
    """float32 copy with nodata as NaN."""
    z = z.astype(np.float32)
    z[z == NODATA] = np.nan
    return z


def raise_by(z, amount):
    """Add amount in place, except on nodata."""
    np.add(z, amount, out=z, where=z != NODATA)
    return z


def shift(z, east, north):
    """Resample z after moving its content by (east, north) metres. Nodata never bleeds."""
    z = blank(z)
    fx, fy = east % 1, north % 1
    ix, iy = int(east // 1), int(north // 1)

    def roll(a, right, up):
        out = np.full_like(a, np.nan)
        h, w = a.shape
        out[max(-up, 0) : h - max(up, 0), max(right, 0) : w + min(right, 0)] = a[
            max(up, 0) : h + min(up, 0), max(-right, 0) : w - max(right, 0)
        ]
        return out

    total = np.zeros_like(z)
    for dx, wx in ((ix, 1 - fx), (ix + 1, fx)):
        for dy, wy in ((iy, 1 - fy), (iy + 1, fy)):
            if wx * wy > 1e-9:
                total += np.float32(wx * wy) * roll(z, dx, dy)
    total[np.isnan(total)] = NODATA
    return total


def align(reference, moving, support, sample=400_000):
    """How far `moving` content sits from `reference`: (east, north, up) metres and residual NMAD.

    Robust least squares on moving - reference = up - east*dz/dx - north*dz/dy.
    """
    a = blank(reference)
    d = blank(moving)
    d -= a
    down, right = np.gradient(a)
    slope = np.hypot(down, right)
    ok = np.isfinite(d + slope) & (support < 1) & (slope > 0.05) & (slope < 1.7)
    i = np.flatnonzero(ok)
    if len(i) < 1000:
        raise ValueError("not enough overlap to align")
    i = np.random.default_rng(0).choice(i, min(len(i), sample), replace=False)
    q = d.ravel()[i].astype(float)
    g = np.c_[-right.ravel()[i], down.ravel()[i], np.ones(len(i))]
    w = np.ones(len(i))
    for _ in range(15):
        p = np.linalg.lstsq(g * np.sqrt(w)[:, None], q * np.sqrt(w), rcond=None)[0]
        r = q - g @ p
        s = 1.4826 * np.median(abs(r - np.median(r)))
        w = np.clip(1 - (r / (4 * s)) ** 2, 0, None) ** 2
    before = 1.4826 * np.median(abs(q - np.median(q)))
    return {"east_m": p[0], "north_m": p[1], "up_m": p[2], "nmad_before_m": before, "nmad_after_m": s, "cells": len(i)}


def distance_within(inside, limit, rows=1000):
    """Distance from each True cell to the nearest False cell, capped at limit.

    Works in overlapping strips because scipy's transform needs ~50 bytes per cell.
    """
    limit = int(np.ceil(limit))
    out = np.full(inside.shape, limit, np.float32)
    for r in range(0, len(inside), rows):
        top = max(r - limit - 1, 0)
        strip = inside[top : r + rows + limit + 1]
        if not strip.all():
            d = distance_transform_edt(strip)[r - top : r - top + rows]
            out[r : r + rows] = np.minimum(d, limit)
    return out


def trim_edge(z, distance):
    """Drop cells within `distance` of the survey's outer edge. Interior holes don't count as edge."""
    parts, _ = label(np.pad(z == NODATA, 1, constant_values=False))
    parts = parts[1:-1, 1:-1]
    size = np.bincount(parts.ravel())
    size[0] = 0
    outside = np.isin(parts, np.flatnonzero(size > 100_000))
    if not outside.any():
        return z
    out = z.copy()
    out[distance_within(~outside, distance + 1) <= distance] = NODATA
    return out


def merge(primary, secondary, feather=FEATHER):
    """Fill primary's gaps from secondary. Returns heights and secondary's weight (0..1)."""
    a, b = primary != NODATA, secondary != NODATA
    weight = 1 - distance_within(a, feather) / np.float32(np.ceil(feather))
    weight[~a] = 1
    weight[~b] = 0
    z = np.where(a, primary, secondary)
    both = a & b & (weight > 0)
    z[both] += weight[both] * (secondary[both] - primary[both])
    return z, weight


def holes(z):
    """Connected nodata regions: total, and those not touching the raster border."""
    parts, n = label(z == NODATA)
    size = np.bincount(parts.ravel(), minlength=n + 1)
    size[0] = 0
    border = np.unique(np.r_[parts[0], parts[-1], parts[:, 0], parts[:, -1]])
    inner = np.setdiff1d(np.flatnonzero(size), border)
    return {
        "valid_fraction": float(np.mean(z != NODATA)),
        "nodata_m2": int(size.sum()),
        "interior_holes": len(inner),
        "interior_hole_m2": int(size[inner].sum()),
        "largest_interior_hole_m2": int(size[inner].max(initial=0)),
    }


def load_nrcan(name):
    """The tile cropped to the environment, padded with nodata where the tile ends first."""
    with rasterio.open(CACHE / name) as src:
        window = rasterio.windows.from_bounds(*BOUNDS, src.transform).round_offsets().round_lengths()
        return src.read(1, window=window, boundless=True, fill_value=NODATA)


def main():
    metro, support = read(CACHE / "mv2022_ground.tif"), read(CACHE / "mv2022_distance.tif")
    datum = cgvd28_to_2013(metro.shape)
    raise_by(metro, datum)
    water, water_support = read(CACHE / "ws2024_ground.tif"), read(CACHE / "ws2024_distance.tif")
    raise_by(water, datum)
    nrcan = load_nrcan("dtm_1m_utm10_w_1_147.tif")

    report = {"datum_shift_m": [float(datum.min()), float(datum.mean()), float(datum.max())], "alignment": {}}
    report["alignment"]["NRCan 2018 before shift"] = align(metro, nrcan, support)
    both = np.maximum(support, water_support)
    report["alignment"]["Watersheds 2024 before shift"] = align(metro, water, both)
    water = shift(water, -WATERSHED_OFFSET[0], -WATERSHED_OFFSET[1])
    report["alignment"]["Watersheds 2024 after shift"] = align(metro, water, both)
    nrcan = shift(trim_edge(nrcan, EDGE_TRIM), -NRCAN_OFFSET[0], -NRCAN_OFFSET[1])
    report["alignment"]["NRCan 2018 after shift"] = align(metro, nrcan, support)

    z, w2 = merge(metro, water)
    del metro, water, both
    z, w3 = merge(z, nrcan)
    del nrcan
    source = np.select([z == NODATA, w3 >= 0.5, w2 >= 0.5], [0, 3, 2], 1).astype(np.uint8)
    support = np.select([source == 1, source == 2], [support, water_support], np.nan).astype(np.float32)
    report["coverage"] = holes(z)
    report["source_fraction"] = {SOURCES[i]: float(np.mean(source == i)) for i in SOURCES}
    report["blended_fraction"] = float(np.mean(((w2 > 0) & (w2 < 1)) | ((w3 > 0) & (w3 < 1))))
    ok = np.isfinite(support)
    report["return_distance_m"] = {str(p): float(np.percentile(support[ok], p)) for p in (50, 95, 99, 100)}

    tags = {"VERTICAL_DATUM": "CGVD2013 (EPSG:6647) metres", "SURFACE": "bare earth, no snow", "LICENSE": "see ATTRIBUTION.md"}
    write(OUT / "elevation_1m.tif", z, **tags)
    write(OUT / "source.tif", source, nodata=0, **{f"VALUE_{k}": v for k, v in SOURCES.items()})
    write(OUT / "ground_return_distance.tif", support, nodata=None)
    del support, source, w2, w3, ok
    canopy(z, datum)
    meta = {
        "name": "Cypress Mountain terrain", "epsg": EPSG, "vertical_datum": "CGVD2013 (EPSG:6647)",
        "bounds": BOUNDS, "resolution_m": 1.0, "local_origin": {"east": ORIGIN[0], "north": ORIGIN[1], "height": 0.0},
        "axes": "x east (grid), y north (grid), z up, metres, no exaggeration", "nodata": NODATA, **report,
    }
    (OUT / "terrain.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(report, indent=1))


def canopy(ground, datum):
    """Vegetation and structures above ground, from each survey's highest returns. Same priority order."""
    height = np.full_like(ground, NODATA)
    for name in ("mv2022cls_surface.tif", "ws2024_surface.tif"):
        top = read(CACHE / name)
        if name.startswith("ws2024"):
            top = shift(top, -WATERSHED_OFFSET[0], -WATERSHED_OFFSET[1])
        fill = (height == NODATA) & (top != NODATA) & (ground != NODATA)
        height[fill] = (top + datum - ground)[fill]
    nrcan = shift(load_nrcan("dsm_1m_utm10_w_1_147.tif"), -NRCAN_OFFSET[0], -NRCAN_OFFSET[1])
    fill = (height == NODATA) & (nrcan != NODATA) & (ground != NODATA)
    height[fill] = (nrcan - ground)[fill]
    height[(height < 0) & (height != NODATA)] = 0
    height[height > 65] = NODATA  # birds and noise, taller than any tree here
    write(OUT / "canopy_height.tif", height)


if __name__ == "__main__":
    main()
