"""Render geometry for the cinematic film: ground tiles, conifers and a physical sky table.

Heights come from the survey. Snow smoothing, pond lids, branch shapes and sky are illustrative.
"""

import numpy as np
import rasterio
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, label, map_coordinates
from scipy.spatial import cKDTree

from terrain import BOUNDS, CACHE, ORIGIN, OUT
from terrain.surface import Terrain

HALF = (BOUNDS[2] - BOUNDS[0]) / 2
FINE, COARSE = 1.25, 5.0  # metres between vertices near the line and elsewhere
REACH = 130.0  # metres of fine ground either side of the line


def snow_ground():
    """Survey heights with interior gaps lidded at rim height, eased over about a metre like settled snow."""
    ground = Terrain.load()
    z = ground.z
    parts, _ = label(np.isnan(z))
    lids = np.zeros(z.shape, bool)
    for i, area in enumerate(find_objects(parts), 1):
        grown = tuple(slice(max(s.start - 12, 0), s.stop + 12) for s in area)
        hole = parts[grown] == i
        rim = z[grown][binary_dilation(hole, iterations=9) & np.isfinite(z[grown])]
        z[grown] = np.where(hole, np.percentile(rim, 20), z[grown])
        lids[grown] |= hole
    return Terrain(gaussian_filter(z, 0.9, mode="nearest"), ground.west, ground.north), lids


def tiles(x, y, z, keep, name, size):
    """Shared-vertex grid cut into square tiles for culling. x, y, z are (rows, cols), north row first."""
    rows, cols = z.shape
    east, north = np.gradient(z, axis=1) / np.gradient(x, axis=1), np.gradient(z, axis=0) / np.gradient(y, axis=0)
    n = np.stack([-east, -north, np.ones_like(z)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    vertex = np.concatenate([np.stack([x, y, z], -1), n], -1).astype("f4")
    out = []
    for r in range(0, rows - 1, size):
        for c in range(0, cols - 1, size):
            block = vertex[r : r + size + 1, c : c + size + 1]
            use = keep[r : r + size, c : c + size][: block.shape[0] - 1, : block.shape[1] - 1]
            if not use.any():
                continue
            i = np.arange(block.shape[0] * block.shape[1]).reshape(block.shape[:2])
            a, b, c_, d = (k[use] for k in (i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]))
            faces = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d], 1)]).astype("i4")
            used = np.unique(faces)
            remap = np.zeros(i.size, "i4")
            remap[used] = np.arange(len(used))
            points = block.reshape(-1, 6)[used]
            out.append((name, points, remap[faces], points[:, :3].min(0), points[:, :3].max(0)))
    return out


def grid(ground, step):
    p = np.arange(-HALF + 0.5, HALF - 0.4, step)
    x, y = np.meshgrid(p, p[::-1])
    return x, y, ground.height(x, y)


def land(ground, line):
    """Fine tiles along the line, coarse tiles over the survey, and 30 m national terrain beyond."""
    x, y, z = grid(ground, COARSE)
    away = cKDTree(line[:, :2]).query(np.stack([x, y], -1).reshape(-1, 2), distance_upper_bound=REACH + 50)[0].reshape(x.shape)
    out = tiles(x, y, np.where(away < REACH, z - 0.6, z), away[1:, :-1] > REACH - 4 * COARSE, "land", 50)
    low, high = line[:, :2].min(0) - REACH - 5, line[:, :2].max(0) + REACH + 5
    fx, fy = np.arange(max(low[0], -HALF + 1), min(high[0], HALF - 1), FINE), np.arange(max(low[1], -HALF + 1), min(high[1], HALF - 1), FINE)
    x, y = np.meshgrid(fx, fy[::-1])
    away = cKDTree(line[:, :2]).query(np.stack([x, y], -1).reshape(-1, 2), distance_upper_bound=REACH + 9)[0].reshape(x.shape)
    out += tiles(x, y, ground.height(x, y), away[1:, :-1] < REACH, "land", 80)
    with rasterio.open(CACHE / "mrdem_context.tif") as src:
        full, t = src.read(1), src.transform
    for step in (1, 3):
        z = full[::step, ::step]
        r, c = np.mgrid[: z.shape[0], : z.shape[1]]
        x, y = t.c + (c * step + 0.5) * t.a - ORIGIN[0], t.f + (r * step + 0.5) * t.e - ORIGIN[1]
        ring = np.maximum(abs(x), abs(y))
        keep = (ring > HALF - 90) & (ring < 11_970) if step == 1 else ring > 11_800
        z = np.where(z < -500, 0, np.where(ring < HALF + 150, z - 12, z)).astype(float)
        out += tiles(x, y, z, keep[1:, :-1], "distance", 64)
    return out


def conifer(seed, detail):
    """Unit-height, unit-width tree as separate triangles: position, normal and how sheltered it is.

    detail 2: drooping fronds in whorls. 1: ragged skirts. 0: two plain cones.
    """
    rng = np.random.default_rng(seed)
    tri, shade = [], []

    def add(a, b, c, s):
        tri.append((a, b, c))
        shade.append(s)

    if detail == 2:
        whorls = 17
        for k in range(whorls):
            t = (k + rng.uniform(-0.2, 0.2)) / whorls
            z, r = 0.06 + 0.90 * t, 0.52 * (1 - max(t, 0)) ** 0.80 * rng.uniform(0.86, 1.08) + 0.012
            count = 11 if k < 6 else 9 if k < 12 else 6
            spin = rng.uniform(0, 6.28)
            for b in range(count):
                a = spin + 2 * np.pi * b / count + rng.normal(0, 0.12)
                reach = r * rng.uniform(0.78, 1.12)
                d, side = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
                droop = rng.uniform(0.035, 0.065) + 0.05 * (1 - t)
                wide = min(0.62 * reach, np.pi * r / count * 1.75)
                s = np.array([0, 0.45, 0.8, 1.0])
                spine = z + 0.022 * np.sin(np.pi * s) - droop * s**1.7
                width = wide * np.array([0.25, 1.0, 0.72, 0.0]) * rng.uniform(0.85, 1.15, 4)
                mid = [d * reach * u + [0, 0, h] for u, h in zip(s, spine)]
                for i in range(3):
                    for q in (1, -1):
                        e0 = mid[i] + q * side * width[i] / 2 - [0, 0, 0.020 + 0.05 * width[i]]
                        e1 = mid[i + 1] + q * side * width[i + 1] / 2 - [0, 0, 0.020 * (i < 2) + 0.05 * width[i + 1]]
                        order = (mid[i], e0, e1, mid[i + 1]) if q < 0 else (mid[i], mid[i + 1], e1, e0)
                        dark = [0.35 + 0.65 * s[i], 0.35 + 0.65 * s[i + 1]]
                        if q < 0:
                            add(order[0], order[1], order[2], (dark[0], dark[0], dark[1]))
                            if i < 2:
                                add(order[0], order[2], order[3], (dark[0], dark[1], dark[1]))
                            else:
                                tri[-1] = (mid[i], e0, mid[i + 1])
                        else:
                            if i < 2:
                                add(order[0], order[1], order[2], (dark[0], dark[1], dark[1]))
                                add(order[0], order[2], order[3], (dark[0], dark[1], dark[0]))
                            else:
                                add(mid[i], mid[i + 1], e0, (dark[0], dark[1], dark[0]))
        for i in range(6):  # trunk and leader
            a, b = 2 * np.pi * i / 6, 2 * np.pi * (i + 1) / 6
            p, q = np.array([np.cos(a), np.sin(a), 0]), np.array([np.cos(b), np.sin(b), 0])
            add(p * 0.045, q * 0.045, np.array([0, 0, 0.75]), (0.35, 0.35, 0.35))
            add(p * 0.022 + [0, 0, 0.90], q * 0.022 + [0, 0, 0.90], np.array([0, 0, 1.0]), (0.8, 0.8, 1))
    else:
        layers, sides = (7, 9) if detail else (2, 5)
        for k in range(layers):
            t = k / layers
            top, low = min(1.0, t + 0.10 + 1.4 / layers), 0.05 + 0.95 * t
            radius, spin = 0.5 * (1 - t) ** 0.85 * rng.uniform(0.9, 1.08), rng.uniform(0, 6.28)
            star = [np.array([np.cos(u) * r, np.sin(u) * r, low - drop]) for u, r, drop in (
                (spin + np.pi * s / sides, radius * (1.0 if s % 2 else 0.58 if detail else 0.9), 0.035 * (s % 2)) for s in range(2 * sides))]
            for s in range(2 * sides):
                add(star[s], star[(s + 1) % (2 * sides)], np.array([0, 0, top]), (0.85, 0.85, 0.5))
    tri = np.array(tri)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    # Lean normals outward so a crown shades as one rounded mass.
    out = tri * [1, 1, 0]
    out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-3) + [0, 0, 0.35]
    blend = 0.62 * n[:, None] + 0.38 * out / np.linalg.norm(out, axis=-1, keepdims=True)
    blend /= np.linalg.norm(blend, axis=-1, keepdims=True)
    return np.concatenate([tri, blend, np.array(shade)[..., None]], -1).reshape(-1, 7).astype("f4")


def forest(line, clear=1.6):
    """Surveyed trees as (x, y, z, height, width, turn, tint). Drops any crown overlapping the line itself."""
    t = np.load(OUT / "trees.npy")
    gap = cKDTree(line[:, :2]).query(t[:, :2])[0]
    t = t[gap > clear]
    rng = np.random.default_rng(3)
    return np.column_stack([t[:, :3], t[:, 3], t[:, 4], rng.uniform(0, 2 * np.pi, len(t)), rng.random(len(t))]).astype("f4")


def shelter(trees, cells=1250):
    """Fraction of sky hidden by nearby crowns, on a grid over the survey."""
    size = 2 * HALF / cells
    c, r = ((trees[:, 0] + HALF) / size).astype(int), ((trees[:, 1] + HALF) / size).astype(int)
    grid_ = np.zeros((cells, cells), "f4")
    np.add.at(grid_, (np.clip(r, 0, cells - 1), np.clip(c, 0, cells - 1)), np.minimum(trees[:, 3] * trees[:, 4] / 60, 1.5))
    return np.clip(1 - np.exp(-gaussian_filter(grid_, 1.3) * 1.6), 0, 1)


# ---- sky --------------------------------------------------------------------------------

EARTH, TOP = 6.36e6, 6.42e6
RAYLEIGH = np.array([5.8e-6, 13.5e-6, 33.1e-6])
OZONE = np.array([0.65e-6, 1.88e-6, 0.085e-6])
MIE, MIE_G = 7e-6, 0.78


def layers(height):
    return np.exp(-height / 8000.0), np.exp(-height / 1200.0), np.maximum(0, 1 - np.abs(height - 25_000) / 15_000)


def depth(start, along, steps=24):
    """Optical depth from start to space, per colour channel."""
    b = (start * along).sum(-1)
    reach = -b + np.sqrt(np.maximum(b * b - (start * start).sum(-1) + TOP**2, 0))
    s = (np.arange(steps) + 0.5) / steps
    q = start[..., None, :] + along[..., None, :] * (reach[..., None] * s)[..., None]
    r, m, o = (v.sum(-1) * reach / steps for v in layers(np.linalg.norm(q, axis=-1) - EARTH))
    return r[..., None] * RAYLEIGH + (m * MIE * 1.1)[..., None] + o[..., None] * OZONE


def sky(toward, height=1000.0, shape=(192, 256), steps=40):
    """Sunlight colour and a sky radiance table for one sun, single scattering plus a soft second bounce.

    Rows run over elevation as sign(e) * sqrt(|e| / 90 deg), columns over azimuth from grid north.
    """
    v = np.linspace(-1, 1, shape[0])
    e = np.sign(v) * v**2 * np.pi / 2
    a = np.arange(shape[1]) * 2 * np.pi / shape[1]
    e, a = np.meshgrid(e, a, indexing="ij")
    look = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], -1)
    eye = np.array([0, 0, EARTH + height])
    b = look @ eye
    reach = -b + np.sqrt(b * b - eye @ eye + TOP**2)
    down = b * b - eye @ eye + EARTH**2
    reach = np.where((down > 0) & (b < 0), -b - np.sqrt(np.maximum(down, 0)), reach)
    cos = look @ toward
    phase_r = 3 / (16 * np.pi) * (1 + cos**2)
    g = MIE_G
    phase_m = 3 / (8 * np.pi) * (1 - g * g) * (1 + cos**2) / ((2 + g * g) * (1 + g * g - 2 * g * cos) ** 1.5)
    total, through = np.zeros((*shape, 3)), np.zeros((*shape, 3))
    s = np.linspace(0, 1, steps + 1) ** 2.0
    for lo, hi in zip(s, s[1:]):
        q = eye + look * (reach * (lo + hi) / 2)[..., None]
        dt = (reach * (hi - lo))[..., None]
        r, m, o = layers(np.linalg.norm(q, axis=-1) - EARTH)
        r, m, o = r[..., None], m[..., None], o[..., None]
        here = (r * RAYLEIGH + m * MIE * 1.1 + o * OZONE) * dt
        light = np.exp(-depth(q, np.broadcast_to(toward, q.shape)))
        spread = 0.055 * np.exp(-0.35 * depth(q, np.broadcast_to([0.0, 0, 1], q.shape))) * max(toward[2], 0.05) ** 0.4
        source = r * RAYLEIGH * (phase_r[..., None] * light + spread) + m * MIE * (phase_m[..., None] * light + spread)
        total += np.exp(-through - here / 2) * source * dt
        through += here
    sun = np.exp(-depth(eye[None], np.asarray(toward)[None]))[0]
    return sun, total, look


def harmonics(table, look):
    """Second order irradiance coefficients of the upper sky, plus light bounced up from snow."""
    v = np.linspace(-1, 1, table.shape[0])
    e = np.sign(v) * v**2 * np.pi / 2
    solid = (np.cos(e) * np.gradient(e))[:, None] * 2 * np.pi / table.shape[1]
    up = look[..., 2] > 0
    flat_ = (table * (up * look[..., 2] * solid)[..., None]).sum((0, 1))
    x, y, z = np.moveaxis(look, -1, 0)
    basis = np.stack([0.282095 + 0 * x, 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y, 1.092548 * y * z,
                      0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)])
    return basis, solid, up, flat_


def ambient(table, look, sun, toward, albedo=0.72):
    """Nine colours to evaluate irradiance at any normal: sky above, sunlit snow below."""
    basis, solid, up, flat_ = harmonics(table, look)
    snow = albedo * (flat_ + sun * max(toward[2], 0) * 0.6) / np.pi
    scene = np.where(up[..., None], table, snow)
    c = np.einsum("khw,hwc,hw->kc", basis, scene, np.broadcast_to(solid, look.shape[:2]))
    lobe = np.array([np.pi] + [2 * np.pi / 3] * 3 + [np.pi / 4] * 5)
    return c * lobe[:, None]


def sample(table, look):
    """Look up the sky table along one direction, for checks."""
    e, a = np.arcsin(look[2]), np.arctan2(look[0], look[1]) % (2 * np.pi)
    row = (np.sign(e) * np.sqrt(abs(e) / (np.pi / 2)) + 1) / 2 * (table.shape[0] - 1)
    col = a / (2 * np.pi) * table.shape[1]
    return np.array([map_coordinates(table[..., k], [[row], [col]], order=1, mode="grid-wrap")[0] for k in range(3)])
