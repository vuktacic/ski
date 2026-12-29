"""Cinematic 1080p60 film of a simulated descent, plus a flyover that draws its line on the mountain.

python -m terrain.cinema FOLDER descent             FOLDER holds film.npz, see skier/policy_trace.py
python -m terrain.cinema FOLDER flyover
python -m terrain.cinema FOLDER descent --still 20 41.5    seconds
python -m terrain.cinema FOLDER descent --draft             fast, rough preview

The path, heading and lean are the simulation's. Terrain and tree positions are surveyed. Limbs,
clothing, snow relief, haze, light level and camera shake are illustrative.
"""

import argparse
import datetime as dt
import subprocess
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import moderngl as gl
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from . import cinema_shaders as glsl
from . import figure, landscape, sun
from .descent_movie import Graphics
from .film_gpu import LINE_FRAG, LINE_VERT, markings

W, H, FPS = 1920, 1080, 60
SHUTTER = 0.35  # fraction of each frame the shutter is open
SUNRISE_LIGHT = dt.datetime(2024, 3, 17, 8, 30, tzinfo=ZoneInfo("America/Vancouver"))
SHAKE_FROM, SHAKE_FULL = 7.5, 15.0  # m/s
SPEED_STOPS = [6, 12, 14.1, 16]  # m/s, the trail colours of the first film
SPEED_COLOURS = np.array([[0.02, 0.29, 0.97], [0, 0.79, 0.93], [1, 0.67, 0.04], [1, 0.15, 0.035]])


PLANNED = (0.02, 0.85, 0.36)  # dashes ahead: white would vanish on sunlit snow


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spread(n):
    """n well spread points in the unit square."""
    k = np.arange(1, n + 1)
    return np.column_stack([k * 0.7548776662466927 % 1, k * 0.5698402909980532 % 1])


# ---- motion -----------------------------------------------------------------------------


def shake(t, strength):
    """Pitch, yaw, roll (radians) and a shift (metres). Smooth, repeatable, and zero at low speed."""
    waves = ((3.1, 1.0, 0.3), (5.3, 0.8, 1.9), (8.7, 0.55, 4.1), (13.1, 0.3, 2.6))
    out = [sum(a * np.sin(2 * np.pi * f * (1 + 0.13 * k) * t + p * (k + 1.7)) for f, a, p in waves) for k in range(6)]
    return np.stack(out, -1) * np.asarray(strength)[..., None] * [0.0011, 0.0009, 0.0013, 0.006, 0.006, 0.009]


class Descent:
    """Skier matrices and a chase camera that rides the track the skier has already cleared."""

    def __init__(self, data, ground):
        f = data["poses"]
        self.poses, self.frames = f, len(f)
        self.speed = np.hypot(f[:, 4], f[:, 5])
        xy = f[:, 1:3]
        z = gaussian_filter1d(ground.height(*xy.T), 2)
        self.centre = np.column_stack([xy, z])
        yaw = np.unwrap(np.radians(f[:, 8]))
        rate = gaussian_filter1d(np.gradient(yaw) * FPS, 12)
        r = 0.65
        up = unit(np.column_stack([ground.height(xy[:, 0] - r, xy[:, 1]) - ground.height(xy[:, 0] + r, xy[:, 1]),
                                   ground.height(xy[:, 0], xy[:, 1] - r) - ground.height(xy[:, 0], xy[:, 1] + r),
                                   np.full(len(f), 2 * r)]))
        up = unit(gaussian_filter1d(up, 5, axis=0))
        side = unit(np.cross(up, np.column_stack([np.cos(yaw), np.sin(yaw), 0 * yaw])))
        world = np.tile(np.eye(4), (len(f), 1, 1))
        world[:, :3, :3] = np.stack([np.cross(side, up), side, up], -1)
        world[:, :3, 3] = self.centre
        lean = np.radians(gaussian_filter1d(f[:, 9], 3))
        steer = np.clip(rate / 0.6, -1, 1)
        tuck = gaussian_filter1d(smoothstep(self.speed, 6, 15) * (1 - 0.6 * np.minimum(1, np.abs(lean) / 0.3)), 25)
        plant = np.zeros(len(f))
        slow = gaussian_filter1d(lean, 10)
        for i in np.flatnonzero((slow[:-1] < 0) != (slow[1:] < 0)):  # a pole touches as the lean changes sides
            if np.abs(slow[max(0, i - 60) : i + 90]).max() > 0.12:
                plant += np.sign(slow[i + 1]) * np.exp(-(((np.arange(len(f)) - i) / 13.0) ** 2))
        # Legs absorb the ground: compress where the surface rises under the skis.
        bump = gaussian_filter1d(z, 4) - gaussian_filter1d(z, 40)
        breathe = np.clip(-bump * 5, -2.5, 2.5) + 0.4 * np.sin(np.arange(len(f)) / FPS * 1.7)
        pose = np.stack([figure.skeleton(*v) for v in zip(lean, steer, tuck, np.clip(plant, -1, 1), breathe)])
        self.bones = world[:, None] @ pose
        self.lean = lean
        self.camera(ground)

    def camera(self, ground):
        t = np.arange(self.frames) / FPS
        steps = np.linalg.norm(np.diff(self.centre[:, :2], axis=0), axis=1)
        arc = np.r_[0, np.cumsum(np.maximum(steps, 1e-5))]
        first = unit(self.centre[25, :2] - self.centre[0, :2])
        lead = np.arange(-20, 0)  # extend the track backwards so the opening shot has somewhere to stand
        track = np.vstack([self.centre[0, :2] + lead[:, None] * first, self.centre[:, :2]])
        length = np.r_[lead, arc]
        back = 6.6 + 1.0 * np.sin(0.21 * t) + 3.5 * (1 - smoothstep(t, 0, 5)) + 4.5 * smoothstep(t, t[-1] - 7, t[-1])
        eye = np.column_stack([np.interp(arc - back, length, track[:, k]) for k in (0, 1)])
        eye = gaussian_filter1d(eye, 24, axis=0, mode="nearest")
        ahead = unit(gaussian_filter1d(self.centre[:, :2] - eye, 20, axis=0, mode="nearest"))
        eye += np.column_stack([-ahead[:, 1], ahead[:, 0]]) * (1.5 * np.sin(0.17 * t + 0.6))[:, None]
        rise = 2.15 + 0.35 * np.sin(0.13 * t + 1) + 2.0 * (1 - smoothstep(t, 0, 5)) + 2.2 * smoothstep(t, t[-1] - 7, t[-1])
        z = np.maximum(ground.height(*eye.T) + rise, self.centre[:, 2] + rise * 0.95)
        self.eye = np.column_stack([eye, gaussian_filter1d(z, 18, mode="nearest")])
        smooth = gaussian_filter1d(self.centre, 5, axis=0, mode="nearest")
        near = smooth + [0, 0, 1.0]
        # Look past the skier so they sit low in the frame with the mountain above them.
        d = unit(near - self.eye)
        pitch = 0.125 * (1 - 0.35 * smoothstep(t, t[-1] - 7, t[-1]))
        self.target = near + np.column_stack([0 * d[:, :2], pitch]) * np.linalg.norm(near - self.eye, axis=1)[:, None]
        self.strength = gaussian_filter1d(smoothstep(self.speed, SHAKE_FROM, SHAKE_FULL), 20)

    def at(self, i):
        """Everything needed at a fractional frame."""
        i = min(max(i, 0), self.frames - 1.001)
        k, u = int(i), i - int(i)
        mix = lambda a: a[k] * (1 - u) + a[k + 1] * u
        eye, target, strength = mix(self.eye), mix(self.target), mix(self.strength)
        s = shake(i / FPS, strength)
        centre = mix(self.centre)
        return dict(eye=eye, target=target, shake=s, centre=centre, bones=mix(self.bones), lens=1.62,
                    focus=np.linalg.norm(centre + [0, 0, 0.9] - eye), flutter=0.0012 + 0.0045 * smoothstep(mix(self.speed), 3, 14))


class Flyover:
    """Arc over the line from above its start to below its end, looking back up."""

    seconds = 20

    def __init__(self, data, ground):
        f = data["poses"]
        self.frames = self.seconds * FPS + 1
        self.poses = f
        line = np.column_stack([f[:, 1:3], ground.height(f[:, 1], f[:, 2])])
        self.line = gaussian_filter1d(line, 8, axis=0)
        top, end = line[0], line[-1]
        d = np.r_[unit(end[:2] - top[:2]), 0]
        r, up, span = np.array([d[1], -d[0], 0]), np.array([0, 0, 1.0]), end - top
        near = lambda s: line[int(s * (len(line) - 1))]
        keys = [
            (0, top - 520 * d + 190 * r + 330 * up, top + 1.25 * span + 190 * up),
            (6, top - 40 * d + 330 * r + 235 * up, near(0.40)),
            (12, near(0.55) + 330 * r + 60 * d + 190 * up, near(0.60)),
            (20, end + 390 * d + 160 * r + 175 * up, near(0.60)),
        ]
        t = [k[0] for k in keys]
        s = np.arange(self.frames) / FPS
        self.eye = CubicSpline(t, [k[1] for k in keys], bc_type="natural")(s)
        self.target = CubicSpline(t, [k[2] for k in keys], bc_type="natural")(s)
        self.eye[:, 2] = np.maximum(self.eye[:, 2], gaussian_filter1d(ground.height(*self.eye[:, :2].T), 60) + 70)
        self.drawn = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.line[:, :2], axis=0), axis=1))]

    def head(self, i):
        return self.drawn[-1] * smoothstep(i / FPS, 1.0, self.seconds - 4.0) + (i / FPS > self.seconds - 4) * 400

    def at(self, i):
        i = min(max(i, 0), self.frames - 1.001)
        k, u = int(i), i - int(i)
        mix = lambda a: a[k] * (1 - u) + a[k + 1] * u
        eye, target = mix(self.eye), mix(self.target)
        return dict(eye=eye, target=target, shake=np.zeros(6), centre=target, bones=None, lens=1.75,
                    focus=np.linalg.norm(target - eye), flutter=0)


# ---- renderer ---------------------------------------------------------------------------


class Renderer:
    def __init__(self, shot, data, ground, samples, scale=1.0, clean=False):
        self.shot, self.samples = shot, samples
        self.size = (int(W * scale) // 2 * 2, int(H * scale) // 2 * 2)
        self.fly = isinstance(shot, Flyover)
        self.near, self.far = (4.0, 60000.0) if self.fly else (0.8, 60000.0)
        self.aperture = 0.0 if self.fly else 0.030  # metres
        self.mist = 2.6e-4 if self.fly else 5.5e-4
        ctx = self.ctx = gl.create_standalone_context(backend="egl", require=430)
        print(ctx.info["GL_RENDERER"], flush=True)
        self.toward = sun.direction(*sun.position(SUNRISE_LIGHT))
        colour, table, look = landscape.sky(self.toward)
        strength = 20.0
        self.uniforms = dict(sunDir=self.toward, sunColour=colour * strength)
        self.ambient = landscape.ambient(table, look, colour, self.toward) * strength
        self.programs = {}
        for name, vert, frag in (
            ("land", glsl.GROUND_VERT, glsl.GROUND_FRAG), ("tree", glsl.TREE_VERT, glsl.TREE_FRAG),
            ("actor", glsl.ACTOR_VERT, glsl.ACTOR_FRAG), ("haze", glsl.SCREEN_VERT, glsl.HAZE_FRAG),
            ("land depth", glsl.GROUND_VERT, glsl.DEPTH_FRAG), ("tree depth", glsl.TREE_VERT, glsl.DEPTH_FRAG),
            ("actor depth", glsl.ACTOR_VERT, glsl.DEPTH_FRAG), ("fill", glsl.SCREEN_VERT, glsl.FILL_FRAG),
            ("bloom", glsl.SCREEN_VERT, glsl.BLOOM_FRAG), ("grade", glsl.SCREEN_VERT, glsl.GRADE_FRAG),
            ("rut", glsl.RUT_VERT, glsl.RUT_FRAG), ("line", glsl.LINE_VERT, glsl.LINE_FRAG),
            ("ink", LINE_VERT, LINE_FRAG),
        ):
            self.programs[name] = ctx.program(vertex_shader=vert, fragment_shader=frag)
        self.lit = [self.programs[k] for k in ("land", "tree", "actor", "haze")]
        self.slots = {}
        self.texture("skyTable", ctx.texture((table.shape[1], table.shape[0]), 3, (table * strength).astype("f4").tobytes(), dtype="f4"))
        self.slots["skyTable"][1].repeat_y = False
        self.geometry(ground)
        self.targets(data, clean)
        self.static_maps()

    # -- plumbing

    def texture(self, name, tex):
        slot = self.slots[name][0] if name in self.slots else len(self.slots)
        self.slots[name] = (slot, tex)
        tex.use(slot)
        for p in self.programs.values():
            if name in p:
                p[name].value = slot

    def set(self, name, value, programs=None):
        for p in programs or self.programs.values():
            if name in p:
                a = np.asarray(value)
                if a.shape == (4, 4):
                    p[name].write(a.T.astype("f4").tobytes())
                elif a.dtype.kind in "iu":
                    p[name].value = int(a)
                else:  # compilers trim array elements a program never reads
                    size = p[name].array_length
                    p[name].write((a[:size] if a.ndim == 2 else a).astype("f4").tobytes())

    def screen(self, program):
        if not hasattr(self, "triangle"):
            self.triangle = self.ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes())
            self.quads = {}
        if program not in self.quads:
            self.quads[program] = self.ctx.vertex_array(self.programs[program], [(self.triangle, "2f", "at")])
        self.quads[program].render(gl.TRIANGLES)

    # -- geometry

    def geometry(self, ground):
        ctx, line = self.ctx, np.column_stack([self.shot.poses[::20, 1:3]])
        began = time.time()
        # Batch tiles into shared buffers so a draw is one call per visible tile.
        self.tiles = []
        for name, points, faces, low, high in landscape.land(ground, line):
            vb, ib = ctx.buffer(points.tobytes()), ctx.buffer(faces.tobytes())
            self.tiles.append((name, low, high,
                               ctx.vertex_array(self.programs["land"], [(vb, "3f 3f", "position", "normal")], ib),
                               ctx.vertex_array(self.programs["land depth"], [(vb, "3f 12x", "position")], ib)))
        self.low, self.high = np.array([t[1] for t in self.tiles]), np.array([t[2] for t in self.tiles])
        self.trees = landscape.forest(line)
        self.kinds = np.random.default_rng(5).integers(0, 4, len(self.trees))
        self.slack = np.random.default_rng(6).uniform(0.86, 1.14, len(self.trees))
        self.instances = ctx.buffer(reserve=self.trees.nbytes)
        self.casters = ctx.buffer(reserve=self.trees.nbytes)
        self.models = {}
        for detail in (0, 1, 2):
            for kind in range(4):
                mesh = ctx.buffer(landscape.conifer(kind, detail).tobytes())
                self.models[detail, kind] = [ctx.vertex_array(self.programs[p], [
                    (mesh, *fmt), (b, "3f 2f 2f/i", "base", "size", "vary") if p == "tree" else (b, "3f 2f 2f/i", "base", "size", "vary"),
                ]) for p, b, fmt in (("tree", self.instances, ("3f 3f 1f", "position", "normal", "shade")),
                                     ("tree depth", self.casters, ("3f 16x", "position")))]
        cover = landscape.shelter(self.trees)
        tex = ctx.texture(cover.shape[::-1], 1, cover.astype("f4").tobytes(), dtype="f4")
        self.texture("shelter", tex)
        if not self.fly:
            vertex, faces, self.inverse = figure.build()
            vb, ib = ctx.buffer(vertex.tobytes()), ctx.buffer(faces.tobytes())
            names = ("position", "normal", "colour", "look", "bone", "weight")
            self.actor = ctx.vertex_array(self.programs["actor"], [(vb, "3f 3f 3f 2f 3f 3f", *names)], ib)
            self.actor_depth = ctx.vertex_array(self.programs["actor depth"], [
                (vb, "3f 3f 12x 2f 3f 3f", "position", "normal", "look", "bone", "weight")], ib)
        print(f"{len(self.tiles)} ground tiles, {len(self.trees)} trees, {time.time() - began:.1f} s", flush=True)

    def visible(self, eye, m, margin=0.0):
        """Tiles and trees inside a clip matrix."""
        corners = np.stack([np.where(np.array(k), self.high, self.low) for k in np.ndindex(2, 2, 2)], 1)
        c = corners @ m[:3, :3].T + m[:3, 3]
        w = corners @ m[3, :3] + m[3, 3]
        out = np.zeros(len(self.tiles), bool)
        for k in (0, 1):
            out |= (c[..., k] > w).all(1) | (c[..., k] < -w).all(1)
        out |= (w < 0).all(1) if m[3, :3].any() else False
        base = self.trees[:, :3] + self.trees[:, 3:4] * [0, 0, 0.5]
        size = self.trees[:, 3] * 0.6 + margin
        q, w = base @ m[:3, :3].T + m[:3, 3], base @ m[3, :3] + m[3, 3]
        s = np.linalg.norm(m[:2, :3], axis=1)
        inside = (np.abs(q[:, 0]) < w + size * s[0]) & (np.abs(q[:, 1]) < w + size * s[1])
        if m[3, :3].any():
            inside &= w > -size
        return np.flatnonzero(~out), inside

    def draw_trees(self, choose, detail, depth):
        """Fill the instance buffer once, then draw each model from its own slice."""
        order, runs, at = [], [], 0
        for (d, kind), arrays in self.models.items():
            pick = np.flatnonzero(choose & (detail == d) & (self.kinds == kind))
            if len(pick):
                order.append(pick)
                runs.append((arrays[depth], at, len(pick)))
                at += len(pick)
        if order:
            buffer = self.casters if depth else self.instances
            buffer.orphan()
            buffer.write(self.trees[np.concatenate(order)].tobytes())
        return runs

    @staticmethod
    def trees_now(runs):
        for array, first, count in runs:
            Renderer.instanced(array, first, count)

    @staticmethod
    def instanced(array, first, count):
        # moderngl has no base-instance argument on render(), so use an indirect command.
        command = array.ctx.buffer(np.array([array.vertices, count, 0, first], "u4").tobytes())
        array.render_indirect(command, mode=gl.TRIANGLES, count=1)
        command.release()

    # -- shadows

    def sun_view(self, centre, width, depth_):
        x = unit(np.cross(self.toward, [0, 0, 1]))
        y = np.cross(self.toward, x)
        m = np.vstack([np.c_[np.array([x, y]) * 2 / width, [0, 0]], np.r_[-self.toward * 2 / depth_, 0], [0, 0, 0, 1]])
        m[:3, 3] = -m[:3, :3] @ centre
        return m

    def shadow_map(self, k, size, width, depth_):
        tex = self.ctx.depth_texture((size, size))
        tex.compare_func = ""
        tex.repeat_x = tex.repeat_y = False
        tex.filter = gl.NEAREST, gl.NEAREST
        self.texture(f"shade{k}", tex)
        self.maps[k] = dict(target=self.ctx.framebuffer(depth_attachment=tex), width=width, depth=depth_, matrix=np.eye(4))
        self.texel[k], self.span[k] = width / size, depth_

    def cast(self, k, centre, details, names=("land", "distance"), grow=0.0):
        s = self.maps[k]
        s["matrix"] = m = self.sun_view(centre, s["width"], s["depth"])
        s["target"].use()
        s["target"].clear()
        self.set("vp", m, [self.programs["land depth"], self.programs["tree depth"]])
        self.set("time", 0.0, [self.programs["tree depth"]])
        tiles, trees = self.visible(None, m)
        for i in tiles:
            if self.tiles[i][0] in names:
                self.tiles[i][4].render()
        if details is not None:
            self.trees_now(self.draw_trees(trees, np.full(len(self.trees), details), 1))
        self.publish()

    def publish(self):
        block = np.stack([s["matrix"].T for s in self.maps]).astype("f4")
        for p in self.lit:
            p["maps"].write(block[: p["maps"].array_length].tobytes())
        self.set("texels", self.texel, self.lit)
        self.set("spans", self.span, self.lit)

    def static_maps(self):
        self.maps, self.texel, self.span = [dict(matrix=np.eye(4)) for _ in range(4)], np.ones(4), np.ones(4)
        line = self.shot.poses[:, 1:3]
        middle = np.r_[(line.min(0) + line.max(0)) / 2, self.shot.poses[:, 3].mean()]
        across = np.linalg.norm(np.ptp(line, axis=0))
        self.shadow_map(0, 2048, 5.2, 60)
        self.shadow_map(1, 4096, 100, 1600)
        self.shadow_map(2, 8192, min(across + (1900 if self.fly else 700), 5200), 6000)
        self.shadow_map(3, 4096, 24000, 40000)
        self.ctx.enable_only(gl.DEPTH_TEST)
        for k, v in self.uniforms.items():
            self.set(k, v)
        self.set("ambient", self.ambient)
        self.cast(3, middle, None)
        self.cast(2, middle, 1)
        self.nearby = None

    # -- per-frame surface marks

    def targets(self, data, clean):
        ctx = self.ctx
        self.colour = ctx.texture(self.size, 4, dtype="f2")
        self.depth = ctx.depth_texture(self.size)
        self.depth.compare_func = ""
        self.depth.filter = gl.NEAREST, gl.NEAREST
        self.main = ctx.framebuffer([self.colour], self.depth)
        self.sum = ctx.texture(self.size, 4, dtype="f4")
        self.gather = ctx.framebuffer([self.sum])
        self.sharp = ctx.texture(self.size, 4, dtype="f2")
        self.sharp_target = ctx.framebuffer([self.sharp])
        self.levels = 7
        self.glows = []
        w, h = self.size
        self.glow = ctx.texture((w // 2, h // 2), 4, dtype="f2")
        self.glow.build_mipmaps(0, self.levels - 1)
        self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.glow.repeat_x = self.glow.repeat_y = False
        self.glow_target = ctx.framebuffer([self.glow])
        self.final = ctx.simple_framebuffer(self.size)
        for name, tex in (("colour", self.colour), ("depth", self.depth), ("sum_", self.sum), ("image", self.sharp), ("source", self.sharp), ("glow", self.glow)):
            if tex is not self.glow:
                tex.repeat_x = tex.repeat_y = False
            self.texture(name, tex)
        blank = ctx.texture((4, 4), 4, bytes(64))
        rut = ctx.texture((4, 4), 1, bytes(64), dtype="f4")
        self.texture("marks", blank)
        self.texture("ruts", rut)
        self.set("ink", 0.0)
        if self.fly:
            self.ribbon()
            return
        rut = ctx.texture((4096, 4096), 1, dtype="f2")
        rut.repeat_x = rut.repeat_y = False
        self.texture("ruts", rut)
        self.rut_target = ctx.framebuffer([rut])
        self.programs["rut"]["half_"].value = 32.0
        self.rut_buffer = ctx.buffer(reserve=4 << 20)
        self.rut_array = ctx.vertex_array(self.programs["rut"], [(self.rut_buffer, "3f 1f", "point", "side")])
        # Where each ski has been, how wide it scraped and how deep it cut.
        f, s = self.shot.poses, self.shot
        yaw = np.radians(f[:, 8])
        side = np.column_stack([-np.sin(yaw), np.cos(yaw)])
        slip, held = np.abs(np.sin(np.radians(f[:, 11]))), f[:, 12] > 0
        travel = unit(np.column_stack([np.cos(yaw + np.radians(f[:, 11]) * 0), np.sin(yaw)]))
        self.tracks = []
        for sign in (1, -1):
            middle = f[:, 1:3] + side * sign * figure.STANCE
            half = 0.085 + 0.75 * slip + 0.05 * f[:, 7]
            depth = (0.020 + 0.040 * np.abs(np.sin(s.lean))) * held
            normal = np.column_stack([-travel[:, 1], travel[:, 0]])
            self.tracks.append((middle, normal, half, depth))
        if not clean and "rays" in data:
            self.draw_ink = markings(data, planned=PLANNED, clear=0.9)
            tex = ctx.texture((4096, 4096), 4)
            tex.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            tex.anisotropy = 8
            self.marks = tex
            self.texture("marks", tex)
            self.marks_target = ctx.framebuffer([tex])
            self.paper = ctx.framebuffer([ctx.renderbuffer((4096, 4096), 4, samples=4)])
            self.ink_buffer = ctx.buffer(reserve=1 << 20)
            self.ink_array = ctx.vertex_array(self.programs["ink"], [(self.ink_buffer, "2f 4f", "point", "tint")])
            self.set("ink", 1.0)
        else:
            self.draw_ink = None

    def ribbon(self):
        """The line itself, lifted just clear of the snow, coloured by simulated speed."""
        line = self.shot.line[::3]
        speed = np.hypot(self.shot.poses[::3, 4], self.shot.poses[::3, 5])
        rgb = np.stack([np.interp(speed, SPEED_STOPS, c) for c in SPEED_COLOURS.T], -1) ** 2.2
        along = np.gradient(line[:, :2], axis=0)
        side = np.column_stack([-along[:, 1], along[:, 0]])
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
        where = self.shot.drawn[::3]
        rows = []
        for s in (1.4, -1.4):
            xy = line[:, :2] + s * side
            rows.append(np.column_stack([xy, self.ground_height(*xy.T) + 0.55, rgb, where]))
        strip = np.stack(rows, 1).reshape(-1, 7).astype("f4")
        self.ribbon_array = self.ctx.vertex_array(self.programs["line"], [(self.ctx.buffer(strip.tobytes()), "3f 3f 1f", "position", "colour", "when")])
        self.programs["line"]["level"].value = 1.5

    def surface(self, i, centre):
        ctx = self.ctx
        self.rut_target.use()
        self.rut_target.clear()
        ctx.enable_only(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE
        near = np.flatnonzero(np.linalg.norm(self.shot.centre[: i + 1, :2] - centre[:2], axis=1) < 46)
        if len(near) > 2:
            s = slice(near[0], near[-1] + 1)
            for middle, normal, half, depth in self.tracks:
                p, wide = middle[s] - centre[:2], (normal * half[:, None] * 1.7)[s]
                q = np.empty((len(p), 2, 4), "f4")
                for k, sign in ((0, 1), (1, -1)):
                    q[:, k, :2], q[:, k, 2], q[:, k, 3] = p + sign * wide, depth[s], sign
                self.rut_buffer.orphan()
                self.rut_buffer.write(q.tobytes())
                self.rut_array.render(gl.TRIANGLE_STRIP, vertices=2 * len(p))
        if self.draw_ink:
            q = self.draw_ink(i)
            self.paper.use()
            self.paper.clear()
            ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
            self.ink_buffer.orphan()
            self.ink_buffer.write(q.tobytes())
            self.ink_array.render(gl.TRIANGLE_STRIP, vertices=len(q))
            ctx.copy_framebuffer(self.marks_target, self.paper)
            self.marks.build_mipmaps()

    # -- frames

    def lens(self, now, blur, wobble):
        """Clip matrix through one lens sample, and the ray basis the haze pass needs."""
        eye, focus, scale = now["eye"], now["focus"], now["lens"]
        f = unit(now["target"] - eye)
        r = unit(np.cross(f, [0, 0, 1]))
        u = np.cross(r, f)
        pitch, yaw, roll, dx, dy, dz = now["shake"]
        f = unit(f + pitch * u + yaw * r)
        r = unit(np.cross(f, u) + roll * u)
        u = np.cross(r, f)
        origin = eye + dx * r + dy * u + dz * np.array([0, 0, 1.0]) + blur[0] * r + blur[1] * u
        sx, sy = scale, scale * W / H
        kx, ky = sx * blur[0] / focus + wobble[0], sy * blur[1] / focus + wobble[1]
        a, b = (self.far + self.near) / (self.far - self.near), -2 * self.far * self.near / (self.far - self.near)
        m = np.array([sx * r + kx * f, sy * u + ky * f, a * f, f])
        clip = np.c_[m, -m @ origin + [0, 0, b, 0]]
        rays = dict(ahead=f - kx * r / sx - ky * u / sy, acrossX=r / sx, acrossY=u / sy)
        return origin, clip, rays

    def frame(self, i):
        ctx, n = self.ctx, self.samples
        now = self.shot.at(i)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.disable(gl.CULL_FACE)
        if not self.fly:
            if self.nearby is None or np.linalg.norm(now["centre"] - self.nearby) > 9:
                ahead = np.r_[unit(now["target"] - now["eye"])[:2] * 14, 0]
                self.nearby = now["centre"].copy()
                self.cast(1, now["centre"] + ahead, 2)
            self.surface(int(round(min(i, self.shot.frames - 1))), now["centre"])
        self.set("skier", now["centre"], [self.programs["land"]])
        ctx.enable_only(gl.DEPTH_TEST)

        _, clip, _ = self.lens(now, (0, 0), (0, 0))
        tiles, trees = self.visible(now["eye"], clip, margin=1.5)
        away = np.linalg.norm(self.trees[:, :3] - now["eye"], axis=1) * self.slack
        detail = np.where(away < 160, 2, np.where(away < 1100, 1, 0))
        # Front to back, so hidden ground is rejected before shading.
        tiles = tiles[np.argsort(np.linalg.norm((self.low + self.high)[tiles] / 2 - now["eye"], axis=1))]
        runs = self.draw_trees(trees & (away < 6500), detail, 0)

        self.gather.use()
        self.gather.clear()
        points, turn = spread(n), np.random.default_rng(i).random(2)
        for j in range(n):
            xi = (points[j] + turn) % 1
            t = i + SHUTTER * ((j + 0.5) / n - 0.5)
            sub = self.shot.at(t)
            angle, radius = 2 * np.pi * xi[1], self.aperture / 2 * np.sqrt(xi[0])
            offset = (((j + 0.5) / n * 7.0 + turn[0]) % 1 - 0.5, (xi[1] * 3 + turn[1]) % 1 - 0.5)
            wobble = 2.2 * offset[0] / self.size[0], 2.2 * offset[1] / self.size[1]
            origin, clip, rays = self.lens(sub, (radius * np.cos(angle), radius * np.sin(angle)), wobble)
            if not self.fly:
                s = self.maps[0]
                s["matrix"] = self.sun_view(sub["centre"] + [0, 0, 0.8], s["width"], s["depth"])
                self.programs["actor"]["bones"].write((sub["bones"] @ self.inverse).transpose(0, 2, 1).astype("f4").tobytes())
                self.programs["actor depth"]["bones"].write((sub["bones"] @ self.inverse).transpose(0, 2, 1).astype("f4").tobytes())
                self.set("flutter", sub["flutter"])
                self.set("time", t / FPS)
                self.set("vp", s["matrix"], [self.programs["actor depth"]])
                ctx.enable_only(gl.DEPTH_TEST)
                s["target"].use()
                s["target"].clear()
                self.actor_depth.render()
                self.publish()
            else:
                self.set("time", t / FPS)
            self.set("vp", clip, [self.programs[k] for k in ("land", "tree", "actor", "line")])
            self.set("eye", origin)
            self.set("salt", j + 64 * (i % 32))
            self.main.use()
            self.main.clear()
            ctx.enable_only(gl.DEPTH_TEST)
            if not self.fly:
                self.actor.render()
            self.trees_now(runs)
            last = None
            for k in tiles:
                name, _, _, array, _ = self.tiles[k]
                if name != last:
                    self.programs["land"]["distant"].value = int(name == "distance")
                    last = name
                array.render()
            if self.fly:
                self.programs["line"]["head"].value = float(self.shot.head(t))
                self.ribbon_array.render(gl.TRIANGLE_STRIP)
            self.gather.use()
            ctx.enable_only(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            for k, v in rays.items():
                self.set(k, v, [self.programs["haze"]])
            self.set("range", [self.near, self.far], [self.programs["haze"]])
            self.set("mist", self.mist)
            self.set("floor_", self.valley)
            self.set("focus", sub["focus"], [self.programs["haze"]])
            self.screen("haze")
        return self.develop(i)

    def develop(self, i):
        ctx, (w, h) = self.ctx, self.size
        ctx.enable_only(gl.NOTHING)
        self.sharp_target.use()
        self.set("scale", 1 / self.samples)
        # Blur diameter in pixels, shared out between the lens samples.
        self.set("gap", self.aperture * self.shot.at(i)["lens"] * w / 2 * 0.75 / np.sqrt(self.samples))
        self.set("pixel", [1 / w, 1 / h], [self.programs["fill"], self.programs["bloom"]])
        self.screen("fill")
        self.glow_target.use()
        self.screen("bloom")
        self.glow.build_mipmaps(0, self.levels - 1)
        self.final.use()
        self.set("levels", self.levels)
        self.set("exposure", self.exposure)
        self.set("seed", float(i % 997))
        self.screen("grade")
        return self.final.read(components=3)


def film(folder, name, options):
    began = time.time()
    data = dict(np.load(folder / "film.npz"))
    ground, _ = landscape.snow_ground()
    shot = (Descent if name == "descent" else Flyover)(data, ground)
    samples = options.samples or (6 if options.draft else 12)
    Renderer.ground_height = staticmethod(ground.height)
    Renderer.valley = float(data["poses"][:, 3].min())
    Renderer.exposure = options.exposure
    r = Renderer(shot, data, ground, samples, 0.5 if options.draft else 1.0, options.clean)
    print(f"ready in {time.time() - began:.0f} s, {shot.frames} frames, {samples} samples each", flush=True)
    picture = lambda raw: Image.frombytes("RGB", r.size, raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if options.still is not None:
        for t in options.still:
            began = time.time()
            path = folder / f"{name}-{t:05.1f}s.png"
            picture(r.frame(round(t * FPS))).save(path)
            print(f"{path} {time.time() - began:.2f} s", flush=True)
        return
    target = folder / f"{name}{'-draft' if options.draft else ''}{'-clean' if options.clean else ''}.mp4"
    part = target.with_suffix(".part.mp4")
    step = 2 if options.draft else 1
    first, last = 0, shot.frames
    if options.span:
        first, last = (min(shot.frames, round(t * FPS)) for t in options.span)
        target = target.with_name(f"{target.stem}-{options.span[0]:g}-{options.span[1]:g}s.mp4")
        part = target.with_suffix(".part.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-s", f"{r.size[0]}x{r.size[1]}", "-pix_fmt", "rgb24",
               "-r", str(FPS // step), "-i", "-", "-vf", "vflip", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-movflags", "+faststart", str(part)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        began = time.time()
        for i in range(first, last, step):
            encoder.stdin.write(r.frame(i))
            if i % 300 == 0 and i > first:
                each = (time.time() - began) / (i - first)
                print(f"{i}/{last}, {(last - i) * each / 60:.1f} min left", flush=True)
        card = Graphics(data["poses"], options.title, r.size[0]).end_card().resize(r.size)
        still = card.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()
        for _ in range(0 if options.span else 4 * FPS // step):
            encoder.stdin.write(still)
    if encoder.returncode:
        raise RuntimeError("encoding failed")
    part.replace(target)
    print(f"{target}, {(time.time() - began) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("shot", choices=("descent", "flyover"))
    parser.add_argument("--title", default="Black Mountain")
    parser.add_argument("--still", nargs="+", type=float, metavar="SECOND")
    parser.add_argument("--span", nargs=2, type=float, metavar=("FROM", "TO"), help="render only these seconds")
    parser.add_argument("--draft", action="store_true", help="half size, 30 fps, few samples")
    parser.add_argument("--clean", action="store_true", help="leave out the painted telemetry")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--exposure", type=float, default=0.75)
    options = parser.parse_args()
    film(options.folder, options.shot, options)


if __name__ == "__main__":
    main()
