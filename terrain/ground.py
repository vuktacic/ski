"""Grid classified LiDAR points to 1 m: bare-earth height, distance to the nearest
real ground return, and highest-return surface height.

Ground cells are linear interpolation inside a Delaunay triangle. A cell stays
nodata when its triangle has an edge longer than MAX_EDGE, so sparse areas become
visible holes instead of invented ground.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import Delaunay, cKDTree

from terrain import BOUNDS, CACHE, EPSG, NODATA
from terrain.raster import write

MAX_EDGE = 25.0
BLOCK, CELL, BORDER = 500, 100, 100
WEST, SOUTH, EAST, NORTH = BOUNDS
SIZE = EAST - WEST


def triangulate(points, west, north, size, max_edge=MAX_EDGE):
    """Heights and nearest-return distances at the centres of a size x size 1 m block."""
    z = np.full((size, size), NODATA, np.float32)
    distance = np.full((size, size), np.inf, np.float32)
    if len(points) < 3:
        return z, distance
    p = points - (west, north, 0)
    try:
        mesh = Delaunay(p[:, :2])
    except Exception:  # all points collinear
        return z, distance
    corners = p[mesh.simplices]
    edge = np.max([np.hypot(*(corners[:, i, :2] - corners[:, i - 1, :2]).T) for i in range(3)], 0)
    x, y = np.meshgrid(np.arange(size) + 0.5, -np.arange(size) - 0.5)
    centres = np.c_[x.ravel(), y.ravel()]
    face = mesh.find_simplex(centres)
    ok = (face >= 0) & (edge[face] <= max_edge)
    t = mesh.transform[face[ok]]
    w = np.einsum("nij,nj->ni", t[:, :2], centres[ok] - t[:, 2])
    w = np.c_[w, 1 - w.sum(1)]
    z.ravel()[ok] = (w * corners[face[ok], :, 2]).sum(1)
    distance[:] = cKDTree(p[:, :2]).query(centres)[0].reshape(size, size)
    return z, distance


def _block(job):
    row, col, folder = job
    points = np.load(folder / "points.npy", mmap_mode="r")
    start = np.load(folder / "start.npy")
    n = SIZE // CELL
    pad = BORDER // CELL
    r0, c0 = row // CELL, col // CELL
    parts = []
    for r in range(max(r0 - pad, 0), min(r0 + BLOCK // CELL + pad, n)):
        a, b = max(c0 - pad, 0), min(c0 + BLOCK // CELL + pad, n)
        parts.append(np.asarray(points[start[r * n + a] : start[r * n + b]]))
    p = np.concatenate(parts)
    west, north = WEST + col, NORTH - row
    near = (p[:, 0] > west - 40) & (p[:, 0] < west + BLOCK + 40)
    near &= (p[:, 1] < north + 40) & (p[:, 1] > north - BLOCK - 40)
    return row, col, *triangulate(p[near], west, north, BLOCK)


def _ground_returns(path):
    with laspy.open(path) as reader:
        crs = reader.header.parse_crs()
        if EPSG not in (crs.to_epsg(), *(c.to_epsg() for c in crs.sub_crs_list)):
            raise ValueError(f"{path}: unexpected CRS")
        for chunk in reader.chunk_iterator(4_000_000):
            keep = np.asarray(chunk.classification) == 2
            p = np.c_[chunk.x[keep], chunk.y[keep], chunk.z[keep]]
            inside = (p[:, 0] >= WEST) & (p[:, 0] < EAST) & (p[:, 1] > SOUTH) & (p[:, 1] <= NORTH)
            yield p[inside]


def grid_ground(files, folder, workers=3):
    folder.mkdir(parents=True, exist_ok=True)
    points = np.concatenate([p for f in files for p in _ground_returns(f)])
    n = SIZE // CELL
    cell = ((NORTH - points[:, 1]) // CELL).astype(int) * n + ((points[:, 0] - WEST) // CELL).astype(int)
    order = np.argsort(cell, kind="stable")
    np.save(folder / "points.npy", points[order])
    np.save(folder / "start.npy", np.searchsorted(cell[order], np.arange(n * n + 1)))
    print(f"{len(points):,} ground returns", flush=True)
    del points, cell, order
    z = np.empty((SIZE, SIZE), np.float32)
    distance = np.empty_like(z)
    jobs = [(r, c, folder) for r in range(0, SIZE, BLOCK) for c in range(0, SIZE, BLOCK)]
    with ProcessPoolExecutor(workers) as pool:
        for i, (r, c, a, b) in enumerate(pool.map(_block, jobs)):
            z[r : r + BLOCK, c : c + BLOCK], distance[r : r + BLOCK, c : c + BLOCK] = a, b
            if i % 25 == 24:
                print(f"gridded {i + 1}/{len(jobs)} blocks", flush=True)
    return z, distance


def grid_surface(files, drop=(7, 18)):
    """Highest non-noise return in each 1 m cell. Empty cells stay nodata."""
    top = np.full(SIZE * SIZE, NODATA, np.float32)
    for f in files:
        with laspy.open(f) as reader:
            for p in reader.chunk_iterator(4_000_000):
                x, y, z = np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)
                keep = ~np.isin(np.asarray(p.classification), drop)
                keep &= (x >= WEST) & (x < EAST) & (y > SOUTH) & (y <= NORTH)
                i = ((NORTH - y[keep]) // 1).astype(int) * SIZE + ((x[keep] - WEST) // 1).astype(int)
                np.maximum.at(top, i, z[keep].astype(np.float32))
        print("surface", Path(f).name, flush=True)
    return top.reshape(SIZE, SIZE)


def main():
    """python -m terrain.ground FOLDER [surface]"""
    what = sys.argv[1]
    files = sorted(p for p in (CACHE / what).iterdir() if p.suffix in (".las", ".laz"))
    if "surface" in sys.argv:
        write(CACHE / f"{what}_surface.tif", grid_surface(files))
        return
    z, distance = grid_ground(files, CACHE / "work" / what)
    write(CACHE / f"{what}_ground.tif", z)
    write(CACHE / f"{what}_distance.tif", distance, nodata=None)
    print(f"{what}: ground valid {np.mean(z != NODATA):.4f}")


if __name__ == "__main__":
    main()
