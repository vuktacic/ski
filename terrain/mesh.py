"""Export the terrain as GLB meshes. Run: python -m terrain.mesh

glTF is y-up, so a local point (east, north, up) is stored as (east, up, -north).
Loaders that convert to z-up (Blender) return the local frame unchanged. One file per
level of detail, split into 500 m tiles whose shared edges match exactly.
"""

import json
import struct

import numpy as np

from terrain import BOUNDS, EPSG, ORIGIN, OUT, SOURCES
from terrain.surface import Terrain

LEVELS = (4, 8, 16)  # metres. Use elevation_1m.tif or Terrain for full resolution.
TILE = 512  # metres: divisible by every level


def tile_mesh(ground, xs, ys):
    """Positions, normals and counter-clockwise triangles on a lattice. Gaps stay open."""
    x, y = np.meshgrid(xs, ys)
    z, normal = ground.height(x, y), ground.normal(x, y)
    ok = np.isfinite(z)
    i = np.full(z.shape, -1)
    sw, se, nw, ne = ok[:-1, :-1], ok[:-1, 1:], ok[1:, :-1], ok[1:, 1:]
    whole = sw & se & nw & ne
    used = np.zeros_like(ok)
    for part in (used[:-1, :-1], used[:-1, 1:], used[1:, :-1], used[1:, 1:]):
        part |= whole
    i[used] = np.arange(used.sum())
    a, b, c, d = i[:-1, :-1][whole], i[:-1, 1:][whole], i[1:, 1:][whole], i[1:, :-1][whole]
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return np.stack([x[used], y[used], z[used]], 1), normal[used], triangles


def y_up(v):
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1).astype("<f4")


def write_glb(path, tiles, extras):
    blob, views, accessors, meshes, nodes = [], [], [], [], []
    offset = 0

    def add(data, target, kind, **bounds):
        nonlocal offset
        raw = data.tobytes()
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        accessors.append({
            "bufferView": len(views) - 1, "componentType": 5125 if data.dtype == np.dtype("<u4") else 5126,
            "count": data.size if kind == "SCALAR" else len(data), "type": kind, **bounds,
        })
        blob.append(raw)
        offset += len(raw)
        return len(accessors) - 1

    for name, (points, normals, triangles) in tiles:
        p = y_up(points)
        position = add(p, 34962, "VEC3", min=p.min(0).tolist(), max=p.max(0).tolist())
        primitive = {
            "attributes": {"POSITION": position, "NORMAL": add(y_up(normals), 34962, "VEC3")},
            "indices": add(triangles.astype("<u4").ravel(), 34963, "SCALAR"), "material": 0,
        }
        meshes.append({"name": name, "primitives": [primitive]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    document = {
        "asset": {"version": "2.0", "generator": "ski terrain.mesh", "copyright": extras["attribution"], "extras": extras},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
        "materials": [{"name": "bare ground", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
        "buffers": [{"byteLength": offset}], "bufferViews": views, "accessors": accessors,
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + offset))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", offset, b"BIN\0"))
        out.writelines(blob)


def export(ground, step, path, extras):
    west, south = BOUNDS[0] - ORIGIN[0] + 2, BOUNDS[1] - ORIGIN[1] + 2  # first lattice line, clear of the raster edge
    size = (BOUNDS[2] - BOUNDS[0] - 4) // step * step
    tiles = []
    for r in range(0, size, TILE):
        for c in range(0, size, TILE):
            xs = west + np.arange(c, min(c + TILE, size) + 1, step)
            ys = south + np.arange(r, min(r + TILE, size) + 1, step)
            mesh = tile_mesh(ground, xs, ys)
            if len(mesh[2]):
                tiles.append((f"tile_{r // TILE:02d}_{c // TILE:02d}", mesh))
    write_glb(path, tiles, {**extras, "vertex_spacing_m": step})
    vertices, triangles = (sum(len(t[1][k]) for t in tiles) for k in (0, 2))
    print(f"{path.name}: {len(tiles)} tiles, {vertices:,} vertices, {triangles:,} triangles, {path.stat().st_size / 1e6:.0f} MB")


def main():
    ground = Terrain.load()
    extras = {
        "horizontal_crs": f"EPSG:{EPSG}", "vertical_datum": "CGVD2013 (EPSG:6647)",
        "origin_east_north_height": [*ORIGIN, 0.0], "units": "metres, no exaggeration",
        "axes": "x east, y up, z south (glTF y-up). East-north-up = (x, -z, y)",
        "attribution": "; ".join(v for k, v in SOURCES.items() if k) + ". See ATTRIBUTION.md",
    }
    for step in LEVELS:
        export(ground, step, OUT / f"terrain_{step}m.glb", extras)


if __name__ == "__main__":
    main()
