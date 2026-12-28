"""Third-person replay of a saved autonomous Cypress simulation using EGL."""

import argparse
import json
import subprocess
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from terrain import OUT
from terrain.surface import Terrain

from .free import ROOT, angle
from .loop_video import MINT, WHITE, H, W, label
from .mountain import surface

VERT = """#version 330
in vec3 pos, color;
uniform vec3 eye,front,right,up;
out vec3 rgb,world;
out float dist;
void main(){
 vec3 v=pos-eye;
 dist=dot(front,v);
 gl_Position=vec4(1.07*dot(v,right),1.902*dot(v,up),1.0004*dist-.20,dist);
 world=pos;rgb=color;
}
"""
FRAG = """#version 330
in vec3 rgb,world;
in float dist;
out vec4 frag;
uniform vec3 skier;
float hash(vec2 p){return fract(sin(dot(p,vec2(41.13,79.7)))*3458.5);}
float noise(vec2 p){vec2 q=floor(p),f=smoothstep(vec2(0),vec2(1),fract(p));
return mix(mix(hash(q),hash(q+vec2(1,0)),f.x),mix(hash(q+vec2(0,1)),hash(q+vec2(1,1)),f.x),f.y);}
void main(){
 vec3 c=rgb;
 if(c.r>1.){
 c.r-=1.;
 c*=.935+.038*noise(world.xy*.95)+.045*noise(world.xy*6.)+.02*hash(gl_FragCoord.xy);
 vec2 q=world.xy-skier.xy-vec2(.15,.15);
 c*=1.-.32*exp(-dot(q,q)*1.45);
 }
 float fog=1.-exp(-.000053*dist*dist);
 frag=vec4(mix(c,vec3(.74,.855,.94),fog),1);
}
"""


def unit(v):
    return v / np.linalg.norm(v)


def mesh(ctx, prog, xyz, c, indices=None):
    buf = ctx.buffer(np.hstack([xyz, c]).astype("f4").tobytes())
    idx = None if indices is None else ctx.buffer(indices.astype("i4").tobytes())
    return ctx.vertex_array(prog, [(buf, "3f 3f", "pos", "color")], idx)


def scenery(ctx, prog, g):
    rows, cols = np.indices(g.z.shape)
    x, y = cols + 0.5 + g.west, g.north - rows - 0.5
    xyz = np.stack([x, y, g.z], axis=-1).reshape(-1, 3)
    shade = np.zeros(g.z.shape)
    trees = np.load(OUT / "trees.npy")
    trees = trees[
        (trees[:, 0] > x.min() + 2)
        & (trees[:, 0] < x.max() - 2)
        & (trees[:, 1] > y.min() + 2)
        & (trees[:, 1] < y.max() - 2)
    ]
    a, b, _, h, w = trees.T
    z = g.height(a, b)
    from scipy.ndimage import gaussian_filter

    shade[(g.north - b).astype(int), (a - g.west).astype(int)] = 1
    shade = gaussian_filter(shade, 2)
    dy, dx = np.gradient(g.z)
    light = np.clip(0.94 + 0.13 * (dx + dy) - np.minimum(0.25, shade * 6), 0.57, 1.02)
    c = light.reshape(-1, 1) * [0.932, 0.979, 1.04] + [1, 0, 0]
    base = np.arange(g.z.size).reshape(g.z.shape)[:-1, :-1].ravel()
    m = g.z.shape[1]
    idx = base[:, None] + [0, m, m + 1, 0, m + 1, 1]
    land = mesh(ctx, prog, xyz, c, idx)
    verts = []
    colors = []
    rng = np.random.default_rng(8)
    phase = rng.random(len(z)) * 6.28
    for tier in range(4):
        radius = w * 0.49 * (1 - 0.19 * tier)
        floor = z + h * (0.045 + 0.185 * tier) - 0.5
        peak = z + h * (0.385 + 0.205 * tier)
        for j in range(7):
            u = phase + j * 2 * np.pi / 7

            def ring(t, radius=radius, floor=floor):
                return np.column_stack(
                    [
                        a + radius * np.cos(t),
                        b + radius * np.sin(t),
                        floor + 0.18 * np.sin(3 * t),
                    ]
                )

            l, r = ring(u), ring(u + 2 * np.pi / 7)
            top = np.column_stack([a, b, peak])
            verts.append(np.stack([l, r, top], axis=1).reshape(-1, 3))
            color = np.array([0.065, 0.185, 0.205]) + tier * 0.021
            light = (0.8 + 0.18 * np.cos(u) + 0.15 * rng.random(len(z)))[:, None]
            colors.append(np.repeat(color * light, 3, axis=0))
            verts.append(
                np.stack(
                    [
                        0.79 * l + 0.21 * top + [0, 0, 0.15],
                        0.79 * r + 0.21 * top + [0, 0, 0.15],
                        top + [0, 0, 0.22],
                    ],
                    axis=1,
                ).reshape(-1, 3)
            )
            colors.append(np.repeat([0.64, 0.76, 0.84] * light, 3, axis=0))
    return land, mesh(ctx, prog, np.vstack(verts), np.vstack(colors))


def figure(g, f):
    p = f[1:4]
    yaw, lean = np.radians(f[8:10])
    up = g.normal(*p[:2])
    side = unit(np.cross(up, [np.cos(yaw), np.sin(yaw), 0]))
    basis = np.array([np.cross(side, up), side, up])
    pts = []
    cols = []

    def rod(a, b, r, color, taper=1):
        a, b = p + np.array([a, b]) @ basis
        u = unit(b - a)
        v = unit(np.cross(u, basis[1] if abs(u @ basis[1]) < 0.9 else up))
        w = np.cross(u, v)
        t = np.arange(12) * np.pi / 6
        ring = r * (np.cos(t[:, None]) * v + np.sin(t[:, None]) * w)
        lo, hi = a + ring, b + taper * ring
        ns = np.roll(lo, -1, axis=0)
        nt = np.roll(hi, -1, axis=0)
        aa = np.tile(a, (12, 1))
        bb = np.tile(b, (12, 1))
        pts.append(
            np.stack([lo, ns, hi, hi, ns, nt, aa, ns, lo, bb, hi, nt], axis=1).reshape(
                -1, 3
            )
        )
        shade = 0.79 + 0.2 * (ring / r) @ np.array([0.6, 0.3, 0.7])
        cols.append(np.repeat(shade[:, None] * color, 12, axis=0))

    dark = [0.07, 0.12, 0.18]
    orange = [1.0, 0.29, 0.06]
    ice = [0.23, 0.91, 0.86]
    tilt = np.array([0, np.sin(lean), np.cos(lean)])
    waist = np.array([-0.16, 0, 0.72])
    chest = waist + 0.55 * tilt + [0.25, 0, 0]
    rod(waist - [0, 0, 0.09], chest, 0.185, orange, 1.13)
    rod(chest + tilt * 0.02, chest + tilt * 0.26 + [0.09, 0, 0], 0.147, dark, 0.89)
    rod(
        chest + tilt * 0.18 + [0.06, 0, 0],
        chest + tilt * 0.21 + [0.07, 0, 0],
        0.146,
        ice,
    )
    rod(
        chest + tilt * 0.26 + [0.09, 0, 0],
        chest + tilt * 0.30 + [0.1, 0, 0],
        0.13,
        dark,
        0.56,
    )
    rod(waist + [-0.12, 0, 0.07], chest + [-0.15, 0, 0.01], 0.119, [0.12, 0.22, 0.29])
    for sign in [-1, 1]:
        b = 0.2 * sign
        rod([-0.8, b, -0.025], [0.84, b, -0.025], 0.05, dark)
        rod([0.84, b, -0.025], [0.98, b, 0.04], 0.05, ice, 0.7)
        rod([-0.8, b, 0.01], [0.81, b, 0.01], 0.027, ice)
        knee = np.array([0.18, b, 0.42]) + [0, 0.13 * np.sin(lean), 0]
        rod([0, b, 0.04], knee, 0.082, dark, 1.08)
        rod(knee, waist + [0, b * 0.58, 0], 0.095, dark, 1.17)
        rod([-0.09, b, 0.08], [0.19, b, 0.08], 0.083, [0.17, 0.27, 0.36])
        elbow = chest + [-0.13, b * 1.67, -0.24]
        hand = elbow + [0.29, b * 0.62, -0.15]
        rod(chest + [0, b * 0.74, 0], elbow, 0.085, orange)
        rod(elbow, hand, 0.078, orange, 0.84)
        rod(hand, hand + [0.07, 0, -0.045], 0.069, dark)
        rod(hand + [0.03, 0, 0.04], [-0.87, b * 3.6, 0.1], 0.014, dark)
    return np.vstack(pts), np.vstack(cols)


def movie(name, preview, folder=ROOT):
    trial = json.loads((folder / f"{name}.json").read_text())
    frames = np.array(trial["frames"])
    lo = np.floor(frames[:, 1:3].min(0)).astype(int) - 185
    hi = np.ceil(frames[:, 1:3].max(0)).astype(int) + 185
    g = surface(Terrain.load(), [*lo, *hi])
    ctx = gl.create_standalone_context(backend="egl")
    ctx.enable(gl.DEPTH_TEST)
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    land, trees = scenery(ctx, prog, g)
    fb = ctx.simple_framebuffer((W, H), samples=4)
    screen = ctx.simple_framebuffer((W, H))
    fb.use()
    yaw = gaussian_filter1d(np.unwrap(angle(frames[:, 4:6])), 10)
    centre = (hi + lo) / 2

    scale = min(
        0.56, 128 / max(1, np.ptp(frames[:, 1])), 209 / max(1, np.ptp(frames[:, 2]))
    )

    def mapxy(a, b):
        return 1178 + scale * (a - centre[0]), 171 - scale * (b - centre[1])

    def frame(i):
        f = frames[i]
        pos = f[1:4]
        direction = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0])
        eye = pos - 5.5 * direction
        eye[2] = g.height(*eye[:2]) + 2.55
        look = pos + 3.8 * direction
        look[2] = g.height(*look[:2]) + 1.52
        front = unit(look - eye)
        right = unit(np.cross(front, [0, 0, 1]))
        up = np.cross(right, front)
        for k, v in [
            ("eye", eye),
            ("front", front),
            ("right", right),
            ("up", up),
            ("skier", pos),
        ]:
            prog[k].value = tuple(v)
        fb.clear(0.74, 0.855, 0.94)
        land.render()
        trees.render()
        if i:
            recent = frames[max(i - 24, 0) : i + 1]
            theta = np.radians(recent[:, 8])
            left = np.column_stack([-np.sin(theta), np.cos(theta)])
            for side in [-0.20, 0.20]:
                track = (
                    recent[:, None, 1:3]
                    + left[:, None, :]
                    * (side + np.array([-0.036, 0.036]))[None, :, None]
                )
                q = track.reshape(-1, 2)
                pts = np.column_stack([q, g.height(*q.T) + 0.012])
                ribbon = mesh(
                    ctx, prog, pts, np.tile([0.64, 0.74, 0.805], (len(pts), 1))
                )
                ribbon.render(mode=gl.TRIANGLE_STRIP)
                ribbon.release()
        skier = mesh(ctx, prog, *figure(g, f))
        skier.render()
        skier.release()
        ctx.copy_framebuffer(screen, fb)
        img = Image.frombytes("RGB", (W, H), screen.read(components=3)).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        d = ImageDraw.Draw(img, "RGBA")
        panel = (11, 32, 49, 222)
        d.rounded_rectangle((26, 25, 420, 104), 12, panel)
        label(d, 46, 36, "CYPRESS   /   AUTONOMOUS SKIING", 18, MINT, True)
        label(
            d,
            46,
            66,
            f"{f[0]:04.1f} s    ·    {np.linalg.norm(f[4:6]):.1f} m/s    ·    {frames[0, 3] - pos[2]:.0f} m drop",
            20,
            WHITE,
            True,
        )
        d.rounded_rectangle((1100, 25, 1254, 317), 12, panel)
        label(d, 1118, 41, "TRACK    N ↑", 16, MINT, True)
        if i:
            d.line([mapxy(*p) for p in frames[: i + 1, 1:3]], fill=MINT, width=4)
        a, b = mapxy(*pos[:2])
        d.ellipse((a - 6, b - 6, a + 6, b + 6), fill="#ffab4c", outline=WHITE, width=2)
        d.line((1117, 291, 1117 + 50 * scale, 291), fill=WHITE, width=2)
        label(d, 1152, 282, "50 m", 14)
        guard = i // 4 in trial["guard_ticks"]
        mode = "Clearance override" if guard else "Learned turn + terrain"
        d.rounded_rectangle((26, 573, 346, 656), 11, panel)
        label(d, 43, 584, mode, 18, "#ffb35e" if guard else MINT, True)
        label(
            d,
            43,
            616,
            f"Lean  {abs(f[9]):.0f}° {'L' if f[9] > 0 else 'R'}    ·    Brake  {f[7]:.0%}",
            18,
        )
        d.rectangle((0, 678, W, H), fill=panel)
        label(
            d,
            25,
            691,
            "Modified terrain  ·  Open Government Licence – Metro Vancouver and Canada    |    © OpenStreetMap contributors, ODbL    |    Skier and snow illustrated",
            14,
        )
        if i in trial.get("flag_frames", []):
            d.rounded_rectangle((26, 115, 310, 159), 10, panel)
            label(d, 43, 125, "Map overlap", 18, "#ffb35e", True)
        if i == len(frames) - 1 and f[0] < 30:
            d.rounded_rectangle((422, 312, 858, 392), 12, panel)
            label(d, 640, 352, "Stopped early", 32, "#ffb35e", True, "mm")
        return img

    if preview:
        for i in [30, 174, 340, 520]:
            i = min(i, len(frames) - 1)
            frame(i).save(folder / f"check{i}.png")
        return
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(folder / "cypress.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(min(600, len(frames))):
            img = frame(i)
            if i == 174:
                img.save(folder / "poster.png")
            proc.stdin.write(img.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--name", default="2025-01-11-7")
    parser.add_argument("--folder", type=Path, default=ROOT)
    movie(**vars(parser.parse_args()))
