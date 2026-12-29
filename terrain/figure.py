"""Illustrative skier: a skinned body in ski clothing, posed from simulated heading and lean.

Ski frame: x forward, y left, z along the snow normal, origin on the snow between the skis.
Shapes are signed distance fields turned into meshes once, in a relaxed stance. Every limb
position is illustrative: the simulation has one torso lean and no arms, knees or poles.
"""

import numpy as np
from scipy.ndimage import map_coordinates

THIGH, SHIN, UPPER, FORE = 0.435, 0.425, 0.285, 0.265
STANCE = 0.17  # half distance between ski centres
BONES = (
    "pelvis", "chest", "head",
    "thighL", "thighR", "shinL", "shinR", "footL", "footR",
    "upperL", "upperR", "foreL", "foreR", "handL", "handR", "poleL", "poleR",
)
B = {name: i for i, name in enumerate(BONES)}
# Materials: 0 shell fabric, 1 rubber or plastic, 2 goggle lens, 3 skin, 4 glossy ski, 5 metal
RED, DARK, NAVY = (0.72, 0.045, 0.012), (0.018, 0.021, 0.027), (0.022, 0.040, 0.075)
TEAL, BONE, ORANGE = (0.015, 0.36, 0.42), (0.74, 0.74, 0.71), (0.9, 0.22, 0.02)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def frame(origin, along, side):
    """Rigid bone matrix: z along the bone, y as close to side as possible."""
    z = unit(along)
    x = unit(np.cross(side, z))
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    m[:3, 3] = origin
    return m


def bend(a, c, first, second, toward):
    """Middle joint of a two-bone limb from a to c, bending toward a direction."""
    d = c - a
    reach = min(np.linalg.norm(d), 0.999 * (first + second))
    d = unit(d)
    c = a + d * reach
    along = (first**2 - second**2 + reach**2) / (2 * reach)
    out = unit(toward - d * (toward @ d))
    return a + d * along + out * np.sqrt(max(first**2 - along**2, 0)), c


def skeleton(lean=0.0, steer=0.0, tuck=0.0, plant=0.0, breathe=0.0):
    """Bone matrices (17, 4, 4). lean: radians, positive left. steer: -1..1 heading change,
    tuck: 0 upright to 1 low and fast. plant: -1..1 pole plant, sign picks the hand."""
    lean = float(np.clip(lean, -0.95, 0.95))
    turn = np.sin(lean)
    out = np.zeros((len(BONES), 4, 4))
    edge = rx(-0.92 * lean)
    ankles, soles = [], []
    for s in (1, -1):
        base = np.array([-0.09 * s * turn, s * (STANCE + 0.012 * abs(turn)), 0.045 * abs(np.sin(0.92 * lean))])
        soles.append(base)
        ankles.append(base + edge @ [0.0, 0, 0.165])
    body = rx(-0.84 * lean)
    height = 0.70 - 0.075 * abs(turn) - 0.07 * tuck + 0.012 * breathe
    pelvis = np.mean(ankles, 0) + body @ [-0.17 - 0.05 * tuck, 0, height]
    pelvis_turn = rx(-0.62 * lean) @ rz(0.10 * steer) @ ry(0.38 + 0.12 * tuck)
    chest_turn = rx(-0.46 * lean) @ rz(0.16 * steer - 0.10 * turn) @ ry(0.66 + 0.30 * tuck + 0.03 * breathe)
    out[B["pelvis"]] = np.eye(4)
    out[B["pelvis"], :3, :3], out[B["pelvis"], :3, 3] = pelvis_turn, pelvis
    waist = pelvis + pelvis_turn @ [0.0, 0, 0.13]
    out[B["chest"]] = np.eye(4)
    out[B["chest"], :3, :3], out[B["chest"], :3, 3] = chest_turn, waist
    neck = waist + chest_turn @ [0.0, 0, 0.42]
    head_turn = rx(-0.16 * lean) @ rz(0.42 * steer) @ ry(0.20 + 0.10 * tuck)
    out[B["head"]] = np.eye(4)
    out[B["head"], :3, :3], out[B["head"], :3, 3] = head_turn, neck + chest_turn @ [0.015, 0, 0.045]
    for i, (s, tag) in enumerate(((1, "L"), (-1, "R"))):
        hip = pelvis + pelvis_turn @ [0, s * 0.10, -0.02]
        knee, ankle = bend(hip, ankles[i], THIGH, SHIN, np.array([1.0, 0.10 * s + 0.75 * turn, 0.15]))
        side = body @ [0, 1, 0]
        out[B["thigh" + tag]] = frame(hip, knee - hip, side)
        out[B["shin" + tag]] = frame(knee, ankle - knee, edge @ [0, 1, 0])
        foot = np.eye(4)
        foot[:3, :3], foot[:3, 3] = edge, soles[i]
        out[B["foot" + tag]] = foot
        shoulder = waist + chest_turn @ [0.0, s * 0.185, 0.355]
        carry = rx(-0.34 * lean) @ rz(0.16 * steer) @ ry(0.10)
        reach = np.clip(s * plant, 0, 1)
        hand = shoulder + carry @ [
            0.35 + 0.10 * reach + 0.05 * tuck, s * (0.17 - 0.07 * tuck), -0.27 - 0.05 * reach + 0.02 * breathe,
        ]
        elbow, hand = bend(shoulder, hand, UPPER, FORE, np.array([-0.55, 0.75 * s, -0.55]))
        out[B["upper" + tag]] = frame(shoulder, elbow - shoulder, [0, 1, 0])
        out[B["fore" + tag]] = frame(elbow, hand - elbow, [0, 1, 0])
        grip = hand + unit(hand - elbow) * 0.055
        swing = np.array([-0.80 + 0.95 * reach - 0.35 * tuck, s * (0.20 - 0.10 * tuck), -0.92 - 0.2 * reach])
        aim = unit(carry @ swing)
        tip = grip + 1.08 * aim
        if tip[2] < 0.03:  # keep the tip out of the snow
            low = (0.03 - grip[2]) / 1.08
            flat = unit(aim[:2]) * np.sqrt(max(1 - low**2, 0))
            aim = np.array([*flat, low])
        out[B["hand" + tag]] = frame(grip, hand - elbow, [0, 1, 0])
        out[B["pole" + tag]] = frame(grip, aim, [0, 1, 0])
    return out


# ---- signed distances -------------------------------------------------------------------


def local(p, m):
    return (p - m[:3, 3]) @ m[:3, :3]


def cone(q, z0, z1, r0, r1, wide=1.0, deep=1.0):
    """Rounded tapering limb along local z. wide and deep stretch the section in y and x."""
    x, y, z = q[..., 0] / deep, q[..., 1] / wide, q[..., 2]
    h = np.clip((z - z0) / (z1 - z0), 0, 1)
    return np.sqrt(x * x + y * y + (z - z0 - h * (z1 - z0)) ** 2) - (r0 + h * (r1 - r0))


def ellipsoid(q, centre, radii):
    k = (q - centre) / radii
    n = np.linalg.norm(k, axis=-1)
    return (n - 1) * n / np.maximum(np.linalg.norm(k / radii, axis=-1), 1e-6)


def box(q, centre, half, r=0.01):
    d = np.abs(q - centre) - np.array(half) + r
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0) - r


def segment(q, a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    h = np.clip(((q - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(q - a - h[..., None] * (b - a), axis=-1) - r


def join(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def folds(q, z, width, turns=26.0, seed=0.0):
    """Cloth creases that run diagonally around a limb and gather near height z."""
    angle = np.arctan2(q[..., 1], q[..., 0])
    wave = np.sin(turns * 4 * (q[..., 2] - z) + 2.2 * np.sin(angle + seed) + 1.3 * np.sin(2 * angle - seed) + seed)
    return (0.5 + 0.5 * wave) ** 1.6 * np.exp(-(((q[..., 2] - z) / width) ** 2))


def nets(f, low, size):
    """Surface nets: one vertex per sign-changing cell, quads across sign-changing edges."""
    inside = f < 0
    corners = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    cells = tuple(n - 1 for n in f.shape)
    count = sum(inside[tuple(slice(c, c + n) for c, n in zip(k, cells))].astype(np.int8) for k in corners)
    active = np.argwhere((count > 0) & (count < 8))
    index = np.full(cells, -1, np.int32)
    index[tuple(active.T)] = np.arange(len(active))
    total, hits = np.zeros((len(active), 3)), np.zeros(len(active))
    for i, a in enumerate(corners):
        for b in corners[i + 1 :]:
            if np.abs(a - b).sum() != 1:
                continue
            u, v = f[tuple((active + a).T)], f[tuple((active + b).T)]
            cross = (u < 0) != (v < 0)
            t = np.where(cross, u / np.where(cross, u - v, 1), 0)
            total += np.where(cross[:, None], a + t[:, None] * (b - a), 0)
            hits += cross
    points = low + size * (active + total / hits[:, None])
    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        a = np.moveaxis(inside, (axis, u, v), (0, 1, 2))
        ids = np.moveaxis(index, (axis, u, v), (0, 1, 2))
        flip = a[:-1, 1:-1, 1:-1] != a[1:, 1:-1, 1:-1]
        i, j, k = np.nonzero(flip)
        quad = np.stack([ids[i, j, k], ids[i, j + 1, k], ids[i, j + 1, k + 1], ids[i, j, k + 1]], 1)
        back = ~a[:-1, 1:-1, 1:-1][i, j, k]
        quad[back] = quad[back][:, ::-1]
        faces.append(quad)
    quads = np.concatenate(faces)
    return points, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


class Part:
    """One field with its bones. shape(p) gives distances, paint(p) gives colour and material."""

    def __init__(self, shape, bones, paint, low, high, size=0.007, spread=0.03):
        self.shape, self.bones, self.paint, self.spread = shape, bones, paint, spread
        axes = [np.arange(a, b + size, size) for a, b in zip(low, high)]
        self.low, self.size = np.array(low, float), size
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).astype(np.float32)
        self.field = np.concatenate([shape(slab) for slab in np.array_split(grid, 8)]).astype(np.float32)

    def mesh(self, rest):
        points, faces = nets(self.field, self.low, self.size)
        grid = ((points - self.low) / self.size).T
        slope = [map_coordinates(g, grid, order=1) for g in np.gradient(self.field)]
        normal = unit(np.stack(slope, -1) + 1e-9)
        colour, material = self.paint(points, normal)
        # Blend each vertex between the bones whose segments pass closest to it.
        d = np.stack([segment(local(points, rest[B[b]]), (0, 0, lo), (0, 0, hi), 0) for b, lo, hi in self.bones], 1)
        weight = np.exp(-(d - d.min(1, keepdims=True)) / self.spread)
        order = np.argsort(-weight, 1)[:, :3]
        chosen = np.take_along_axis(weight, order, 1)
        chosen = np.pad(chosen / chosen.sum(1, keepdims=True), ((0, 0), (0, 3 - chosen.shape[1])))
        ids = np.array([B[b[0]] for b in self.bones])[order]
        ids = np.pad(ids, ((0, 0), (0, 3 - ids.shape[1])))
        return points, normal, colour, material, ids, chosen, faces


def flat(colour, material):
    return lambda p, n: (np.tile(colour, (len(p), 1)).astype(float), np.full(len(p), material, float))


def clothing(rest):
    m = {b: rest[i] for b, i in B.items()}
    parts = []

    def torso(p, grow=0.0):
        q, h = local(p, m["chest"]), local(p, m["pelvis"])
        d = cone(q, 0.02, 0.30, 0.122, 0.138, 1.24, 0.92)
        d = join(d, segment(q, (-0.005, -0.15, 0.345), (-0.005, 0.15, 0.345), 0.078), 0.07)
        d = join(d, cone(h, -0.10, 0.10, 0.146, 0.128, 1.16, 1.0), 0.06)
        return d - grow

    def jacket(p):
        q, h = local(p, m["chest"]), local(p, m["pelvis"])
        d = torso(p, 0.012)
        d -= 0.008 * folds(q, 0.03, 0.09, 17, 0.4) + 0.004 * folds(q, 0.20, 0.14, 11, 2.0)
        for tag, s in (("L", 1), ("R", -1)):
            a, f = local(p, m["upper" + tag]), local(p, m["fore" + tag])
            sleeve = cone(a, 0, UPPER, 0.074, 0.060) - 0.0065 * folds(a, UPPER * 0.93, 0.08, 21, s)
            sleeve -= 0.005 * folds(a, 0.05, 0.05, 20, 2 + s)
            lower = cone(f, 0, FORE - 0.03, 0.061, 0.049) - 0.0065 * folds(f, 0.03, 0.08, 21, 1 + s)
            lower -= 0.004 * folds(f, FORE - 0.06, 0.05, 26, s)
            d = join(d, join(sleeve, lower, 0.03), 0.035)
        # Loose hem over the trousers, then collar and a folded hood behind the neck.
        skirt = cone(h, -0.22, 0.02, 0.146, 0.146, 1.14, 0.94) - 0.007 * folds(h, -0.13, 0.08, 9, 1.0)
        for tag in "LR":  # the hem drapes over both thighs
            skirt = join(skirt, cone(local(p, m["thigh" + tag]), 0, 0.22, 0.124, 0.112, 1.0, 1.04), 0.04)
        d = join(d, skirt, 0.03)
        d = np.maximum(d, -(h[..., 2] + 0.175 - 0.26 * np.minimum(h[..., 0], 0.02)))
        collar = cone(q, 0.36, 0.445, 0.077, 0.070)
        d = join(d, np.maximum(collar, q[..., 2] - 0.452), 0.02)
        hood = ellipsoid(q, np.array([-0.085, 0, 0.405]), np.array([0.062, 0.115, 0.052]))
        hood = np.maximum(hood, -ellipsoid(q, np.array([-0.06, 0, 0.452]), np.array([0.052, 0.085, 0.045])))
        d = join(d, hood, 0.018)
        # Raised storm flap and pressed-in seams.
        flap = (np.abs(q[..., 1]) < 0.017) & (q[..., 0] > 0)
        return d - 0.0035 * flap

    def jacket_paint(p, n):
        q, h = local(p, m["chest"]), local(p, m["pelvis"])
        colour = np.tile(RED, (len(p), 1)).astype(float)
        near = np.stack([segment(local(p, m[b]), (0, 0, 0), (0, 0, k), 0) for b, k in
                         (("chest", 0.3), ("upperL", UPPER), ("upperR", UPPER), ("foreL", FORE), ("foreR", FORE))], 1).argmin(1)
        body = near == 0
        # Darker yoke across the shoulders with a pale piping line under it.
        yoke = q[:, 2] - 0.268 - 0.35 * np.abs(q[:, 1])
        colour[body & (yoke > 0)] = NAVY
        colour[body & (np.abs(yoke) < 0.006)] = BONE
        colour[body & (np.abs(q[:, 1]) < 0.005) & (q[:, 0] > 0)] = DARK
        for k, tag in ((1, "L"), (2, "R")):
            a = local(p, m["upper" + tag])
            colour[(near == k) & (a[:, 2] < 0.075)] = NAVY
            colour[(near == k) & (np.abs(a[:, 2] - 0.075) < 0.006)] = BONE
        for k, tag in ((3, "L"), (4, "R")):
            f = local(p, m["fore" + tag])
            colour[(near == k) & (f[:, 2] > FORE - 0.055)] = DARK
        colour[h[:, 2] < -0.158 + 0.26 * np.minimum(h[:, 0], 0.02)] = DARK
        colour[body & (q[:, 2] > 0.440)] = DARK
        return colour, np.zeros(len(p))

    arms = [("upperL", 0, UPPER), ("upperR", 0, UPPER), ("foreL", 0, FORE), ("foreR", 0, FORE)]
    hem = [("thighL", 0.08, 0.2), ("thighR", 0.08, 0.2)]
    parts.append(Part(jacket, [("pelvis", -0.12, 0.08), ("chest", 0.04, 0.34), *hem, *arms], jacket_paint,
                      (-0.50, -0.56, 0.55), (0.48, 0.56, 1.52)))

    def trousers(p):
        h = local(p, m["pelvis"])
        d = cone(h, -0.09, 0.06, 0.142, 0.125, 1.14, 1.0)
        for tag, s in (("L", 1), ("R", -1)):
            t, k = local(p, m["thigh" + tag]), local(p, m["shin" + tag])
            thigh = cone(t, 0, THIGH, 0.106, 0.082, 1.0, 1.04) - 0.007 * folds(t, THIGH * 0.95, 0.10, 17, s)
            thigh -= 0.006 * folds(t, 0.06, 0.08, 16, 3 + s)
            shin = cone(k, 0, SHIN - 0.05, 0.082, 0.098, 1.0, 1.06) - 0.007 * folds(k, 0.04, 0.09, 17, 2 + s)
            shin -= 0.009 * folds(k, SHIN - 0.13, 0.08, 14, s)
            shin = np.maximum(shin, k[..., 2] - (SHIN - 0.055))
            d = join(d, join(thigh, shin, 0.03), 0.03)
        return d

    def trousers_paint(p, n):
        colour = np.tile(NAVY, (len(p), 1)).astype(float) * 1.15
        for tag, s in (("L", 1), ("R", -1)):
            t, k = local(p, m["thigh" + tag]), local(p, m["shin" + tag])
            close = segment(k, (0, 0, 0.03), (0, 0, SHIN), 0) < 0.135
            colour[close & (k[:, 2] > SHIN - 0.15) & (s * k[:, 1] < -0.02)] = DARK  # scuff guard
            outer = (s * t[:, 1] > 0.05) & (np.abs(t[:, 0]) < 0.006) & (t[:, 2] > 0.05) & (t[:, 2] < THIGH)
            colour[outer] = RED
        return colour, np.zeros(len(p))

    legs = [("thighL", 0.04, THIGH), ("thighR", 0.04, THIGH), ("shinL", 0, SHIN), ("shinR", 0, SHIN)]
    parts.append(Part(trousers, [("pelvis", -0.05, 0.05), *legs], trousers_paint,
                      (-0.42, -0.34, 0.12), (0.36, 0.34, 1.02)))

    # Backpack, carried by the chest.
    def pack(p):
        q = local(p, m["chest"])
        d = box(q, (-0.185, 0, 0.17), (0.066, 0.128, 0.205), 0.045)
        d = join(d, box(q, (-0.258, 0, 0.115), (0.026, 0.098, 0.115), 0.022), 0.012)
        d = join(d, box(q, (-0.19, 0, 0.375), (0.068, 0.115, 0.030), 0.024), 0.008)
        d -= 0.004 * folds(q, 0.02, 0.10, 12, 0.7)
        for s in (1, -1):
            d = np.minimum(d, box(q, (-0.19, s * 0.131, 0.17), (0.060, 0.006, 0.011), 0.004))
            d = np.minimum(d, box(q, (-0.19, s * 0.131, 0.05), (0.060, 0.006, 0.011), 0.004))
            # Shoulder strap: a band standing just off the jacket.
            band = np.abs(torso(p, 0.026)) - 0.006
            d = np.minimum(d, np.maximum.reduce([band, np.abs(q[..., 1] - s * 0.105) - 0.024, 0.02 - q[..., 2], q[..., 2] - 0.46]))
        d = np.minimum(d, np.maximum.reduce([np.abs(torso(p, 0.026)) - 0.005, np.abs(q[..., 2] - 0.245) - 0.009, -q[..., 0]]))
        return d

    def pack_paint(p, n):
        q = local(p, m["chest"])
        colour = np.tile(DARK, (len(p), 1)).astype(float) * 1.5
        body = q[:, 0] < -0.10
        colour[body & (q[:, 2] > 0.338)] = TEAL
        pocket = (q[:, 0] < -0.245) & (np.abs(q[:, 1]) < 0.095)
        colour[pocket] = np.array(NAVY) * 1.6
        colour[pocket & (np.abs(q[:, 2] - 0.196) < 0.005)] = BONE
        colour[pocket & (np.hypot(q[:, 1], q[:, 2] - 0.12) < 0.024)] = ORANGE
        return colour, np.zeros(len(p))

    parts.append(Part(pack, [("chest", 0, 0.35)], pack_paint, (-0.55, -0.24, 0.72), (0.34, 0.24, 1.48), 0.006))

    # Head: helmet, goggles, neck tube.
    c = np.array([0.02, 0, 0.115])

    def helmet(p):
        q = local(p, m["head"])
        d = ellipsoid(q, c + [-0.010, 0, 0.022], np.array([0.136, 0.111, 0.127]))
        ears = join(ellipsoid(q, c + [-0.015, 0.078, -0.055], np.array([0.052, 0.036, 0.062])),
                    ellipsoid(q, c + [-0.015, -0.078, -0.055], np.array([0.052, 0.036, 0.062])), 0.004)
        opening = np.maximum(-(q[..., 0] - 0.062), q[..., 2] - 0.145)  # face opening
        shell = np.maximum(d, -(q[..., 2] - 0.062))
        shell = np.maximum(shell, -opening)
        shell = join(shell, ears, 0.02)
        brim = np.maximum(np.abs(ellipsoid(q, c + [-0.002, 0, 0.022], np.array([0.150, 0.116, 0.128]))) - 0.004,
                          np.maximum(np.abs(q[..., 2] - 0.152) - 0.007, 0.05 - q[..., 0]))
        shell = join(shell, brim, 0.008)
        for y in (-0.052, 0, 0.052):  # vents
            shell = np.maximum(shell, -box(q, (-0.02, y, 0.262), (0.055 - 0.3 * abs(y), 0.0085, 0.030), 0.008))
        return shell

    def helmet_paint(p, n):
        q = local(p, m["head"])
        colour = np.tile(BONE, (len(p), 1)).astype(float)
        colour[(np.abs(q[:, 1]) < 0.020) & (q[:, 0] < 0.09)] = RED
        colour[(q[:, 2] < 0.085) & (np.abs(q[:, 1]) > 0.06)] = DARK
        strap = np.abs(q[:, 2] - 0.118 - 0.12 * q[:, 0]) < 0.017
        colour[strap] = DARK
        colour[strap & (np.abs(q[:, 2] - 0.118 - 0.12 * q[:, 0]) < 0.004)] = TEAL
        return colour, np.where(strap, 0.0, 1.0)

    head = m["head"][:3, 3]
    lo, hi = head - [0.20, 0.17, 0.12], head + [0.24, 0.17, 0.32]
    parts.append(Part(helmet, [("head", 0, 0.2)], helmet_paint, lo, hi, 0.005))

    def face(p):
        q = local(p, m["head"])
        d = ellipsoid(q, c + [0.004, 0, -0.012], np.array([0.096, 0.076, 0.112]))
        d = join(d, ellipsoid(q, c + [0.094, 0, -0.030], np.array([0.020, 0.013, 0.022])), 0.02)
        return join(d, segment(q, (-0.03, 0, -0.07), (0.0, 0, 0.03), 0.060), 0.03)

    def face_paint(p, n):
        q = local(p, m["head"])
        tube = q[:, 2] < 0.066
        return np.where(tube[:, None], DARK, (0.50, 0.27, 0.18)), np.where(tube, 0.0, 3.0)

    parts.append(Part(face, [("head", 0, 0.2)], face_paint, lo, hi, 0.006))

    def goggles(p):
        q = local(p, m["head"])
        shell = np.abs(ellipsoid(q, c + [0.004, 0, 0.0], np.array([0.122, 0.106, 0.128]))) - 0.007
        window = np.maximum(np.abs(q[..., 2] - 0.112) - 0.040 + 0.10 * np.abs(q[..., 1]), 0.055 - q[..., 0])
        return np.maximum(shell, window)

    def goggles_paint(p, n):
        q = local(p, m["head"])
        rim = np.abs(q[:, 2] - 0.112) - 0.040 + 0.10 * np.abs(q[:, 1]) > -0.008
        rim |= q[:, 0] < 0.066
        return np.where(rim[:, None], DARK, (0.95, 0.42, 0.08)), np.where(rim, 1.0, 2.0)

    parts.append(Part(goggles, [("head", 0, 0.2)], goggles_paint, lo, hi, 0.005))

    for tag, s in (("L", 1), ("R", -1)):
        hand, pole, fore, foot = m["hand" + tag], m["pole" + tag], m["fore" + tag], m["foot" + tag]

        def glove(p, hand=hand, pole=pole, fore=fore):
            q, g, f = local(p, hand), local(p, pole), local(p, fore)
            d = ellipsoid(q, np.array([0.0, 0, 0.0]), np.array([0.047, 0.050, 0.060]))
            for k in range(4):  # fingers wrapped round the grip
                a = np.linspace(-0.4, 3.0, 5)
                ring = [np.array([0.036 * np.cos(u), 0.036 * np.sin(u), -0.034 + 0.023 * k]) for u in a]
                for u, v in zip(ring, ring[1:]):
                    d = join(d, segment(g, u, v, 0.0145), 0.007)
            cuff = np.maximum(cone(f, FORE - 0.085, FORE + 0.02, 0.060, 0.044), -(f[..., 2] - FORE + 0.085))
            return join(d, cuff, 0.02)

        def glove_paint(p, n, fore=fore):
            f = local(p, fore)
            colour = np.tile(DARK, (len(p), 1)).astype(float) * 1.3
            colour[np.abs(f[:, 2] - FORE + 0.045) < 0.010] = TEAL
            return colour, np.zeros(len(p))

        at = hand[:3, 3]
        parts.append(Part(glove, [("hand" + tag, -0.02, 0.05)], glove_paint, at - 0.17, at + 0.13, 0.005))

        def boot(p, foot=foot, shin=m["shin" + tag], s=s):
            q, k = local(p, foot), local(p, shin)
            d = box(q, (0.015, 0, 0.098), (0.155, 0.051, 0.030), 0.024)
            d = join(d, ellipsoid(q, np.array([0.045, 0, 0.118]), np.array([0.105, 0.047, 0.048])), 0.02)
            cuff = np.maximum(cone(k, SHIN - 0.18, SHIN, 0.058, 0.059, 0.92, 1.1), -(k[..., 2] - SHIN + 0.15))
            d = join(d, cuff, 0.03)
            for x, z in ((0.045, 0.142), (0.095, 0.128)):
                d = join(d, box(q, (x, s * 0.030, z), (0.010, 0.034, 0.007), 0.004), 0.003)
            for z in (SHIN - 0.09, SHIN - 0.035):
                d = join(d, box(k, (0.055, s * 0.032, z), (0.022, 0.036, 0.009), 0.004), 0.003)
            # Binding: toe piece, heel piece, brake plate.
            d = np.minimum(d, box(q, (0.195, 0, 0.062), (0.040, 0.035, 0.028), 0.010))
            d = np.minimum(d, box(q, (-0.185, 0, 0.068), (0.048, 0.032, 0.034), 0.012))
            return np.minimum(d, box(q, (0.0, 0, 0.040), (0.225, 0.036, 0.010), 0.004))

        def boot_paint(p, n, foot=foot, shin=m["shin" + tag], s=s):
            q, k = local(p, foot), local(p, shin)
            colour = np.tile(BONE, (len(p), 1)).astype(float) * 0.9
            binding = (np.abs(q[:, 0] - 0.005) > 0.152) | (q[:, 2] < 0.064)
            colour[binding] = np.array(DARK) * 1.4
            colour[(np.abs(q[:, 0] + 0.185) < 0.05) & (q[:, 2] > 0.088)] = ORANGE
            buckle = (s * q[:, 1] > 0.02) & ((np.abs(q[:, 0] - 0.045) < 0.012) | (np.abs(q[:, 0] - 0.095) < 0.012)) & (q[:, 2] > 0.115)
            colour[buckle] = DARK
            colour[(k[:, 2] < SHIN - 0.02) & (k[:, 2] > SHIN - 0.26) & (q[:, 2] > 0.17)] = np.array(DARK) * 1.5
            return colour, np.ones(len(p))

        at = foot[:3, 3]
        parts.append(Part(boot, [("foot" + tag, 0, 0.1)], boot_paint, at + [-0.26, -0.11, 0.02], at + [0.26, 0.11, 0.40], 0.005))
    return parts


# ---- skis and poles ---------------------------------------------------------------------


def tube(z, radius, sides=14):
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    points = np.concatenate([ring * r + [0, 0, h] for h, r in zip(z, radius)])
    normal = np.tile(ring, (len(z), 1))
    i, j = np.meshgrid(np.arange(len(z) - 1), np.arange(sides), indexing="ij")
    a, b = (i * sides + j).ravel(), (i * sides + (j + 1) % sides).ravel()
    return points, normal, np.concatenate([np.stack([a, b, b + sides], 1), np.stack([a, b + sides, a + sides], 1)])


def ski():
    """172 cm all-mountain shape: 126 / 88 / 112 mm with a rockered tip."""
    x = np.concatenate([np.linspace(-0.80, 0.78, 80), np.linspace(0.785, 0.92, 34)])
    half = 0.5 * (0.088 + np.where(x > 0, 0.038, 0.026) * np.abs(x / 0.76) ** 2.1)
    half *= np.sqrt(np.clip((0.922 - x) / 0.13, 0, 1)) ** 0.9 * np.sqrt(np.clip((x + 0.812) / 0.03, 0, 1))
    lift = 0.10 * np.clip((x - 0.66) / 0.26, 0, 1) ** 2.2 + 0.025 * np.clip((-0.66 - x) / 0.14, 0, 1) ** 2
    thick = np.interp(x, [-0.8, -0.3, 0.25, 0.92], [0.007, 0.018, 0.019, 0.006])
    strips, tilt = [], np.gradient(lift, x)
    along = unit(np.stack([np.ones_like(x), 0 * x, tilt], -1))
    up = np.cross(along, [0, 1, 0])
    y = np.linspace(-1, 1, 25)
    top = np.stack([np.repeat(x[:, None], 25, 1), half[:, None] * y, (lift + thick)[:, None] - 0.0025 * y**4 * np.ones((len(x), 1))], -1)
    under = top * [1, 1, 0] + np.stack([0 * top[..., 0], 0 * top[..., 0], np.repeat(lift[:, None], 25, 1)], -1)
    quad = lambda r, c: (lambda i, j: np.concatenate([
        np.stack([i * c + j, (i + 1) * c + j, (i + 1) * c + j + 1], -1).reshape(-1, 3),
        np.stack([i * c + j, (i + 1) * c + j + 1, i * c + j + 1], -1).reshape(-1, 3)]))(*np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing="ij"))
    u, v = top[..., 0].ravel(), np.tile(y, len(x))
    paint = np.tile(TEAL, (len(u), 1)).astype(float)
    paint[(u + 0.16 * v) % 0.46 < 0.13] = NAVY
    paint[np.abs(v - 0.55 * np.sin(4 * u)) < 0.10] = BONE
    paint[u > 0.70] = NAVY
    paint[np.abs(u - 0.70) < 0.012] = ORANGE
    paint[np.abs(v) > 0.93] = DARK
    strips.append((top.reshape(-1, 3), np.repeat(up, 25, 0), paint, 4, quad(len(x), 25)))
    strips.append((under.reshape(-1, 3), -np.repeat(up, 25, 0), np.tile(DARK, (len(u), 1)), 4, quad(len(x), 25)[:, ::-1]))
    for s, col in ((-1, 0), (1, -1)):
        wall = np.stack([under[:, col], top[:, col]], 1)
        strips.append((wall.reshape(-1, 3), np.tile([0, s, 0.0], (2 * len(x), 1)),
                       np.tile([0.30, 0.31, 0.33], (2 * len(x), 1)), 5, quad(len(x), 2)))
    return strips


def rod():
    z = np.array([-0.075, -0.07, 0.055, 0.075, 0.08, 1.0, 1.04, 1.075, 1.08])
    r = np.array([0.004, 0.019, 0.016, 0.014, 0.0085, 0.0062, 0.006, 0.0035, 0.0005])
    p, n, f = tube(z, r)
    colour = np.repeat(np.array([DARK] * 4 + [ORANGE] + [BONE] * 2 + [(0.4, 0.4, 0.42)] * 2, float), 14, 0)
    out = [(p, n, colour, 5, f)]
    z, r = np.array([0.998, 1.0, 1.008, 1.012]), np.array([0.006, 0.047, 0.046, 0.006])
    p, n, f = tube(z, r, 20)
    out.append((p, np.where(p[:, 2:] > 1.004, [0, 0, 1.0], [0, 0, -1.0]) + 0.3 * n, np.tile(DARK, (len(p), 1)) * 1.5, 1, f))
    return out


VERTEX = np.dtype([("position", "f4", 3), ("normal", "f4", 3), ("colour", "f4", 3), ("look", "f4", 2),
                   ("bone", "f4", 3), ("weight", "f4", 3)])


def build():
    """Vertices in the relaxed stance, triangles, and inverse rest matrices for skinning."""
    rest = skeleton()
    pieces, fields = [], []
    parts = clothing(rest)
    for part in parts:
        pieces.append(part.mesh(rest))
        fields.append(part)
    for tag in "LR":
        for bone, strips in (("foot", ski()), ("pole", rod())):
            m = rest[B[bone + tag]]
            for p, n, colour, material, faces in strips:
                k = len(p)
                pieces.append((p @ m[:3, :3].T + m[:3, 3], unit(n + 1e-9) @ m[:3, :3].T, colour, np.full(k, float(material)),
                               np.tile([B[bone + tag], 0, 0], (k, 1)), np.tile([1.0, 0, 0], (k, 1)), faces))
    total = sum(len(p[0]) for p in pieces)
    out, faces, at = np.zeros(total, VERTEX), [], 0
    for p, n, colour, material, ids, weight, tri in pieces:
        k = slice(at, at + len(p))
        # Occlusion: how much closer the other surfaces are than open space would be.
        open_ = np.ones(len(p))
        for reach in (0.02, 0.05, 0.11):
            q = p + n * reach
            d = np.full(len(p), reach)
            for part in fields:
                grid = ((q - part.low) / part.size).T
                d = np.minimum(d, map_coordinates(part.field, grid, order=1, cval=1.0))
            open_ *= np.clip(0.35 + 0.65 * d / reach, 0.25, 1)
        out["position"][k], out["normal"][k], out["colour"][k] = p, n, colour
        out["look"][k] = np.stack([material, open_], 1)
        out["bone"][k], out["weight"][k] = ids, weight
        faces.append(tri + at)
        at += len(p)
    return out, np.concatenate(faces).astype(np.int32), np.linalg.inv(rest)
