"""Render the saved feedback trials with a downhill camera and a local path map."""

import json
import subprocess
from math import cos, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .closed_loop import DEST

W, H = 1280, 720
FONT = "DejaVuSans"
WHITE = "#f6fafc"
MINT = "#51e6c4"
BLUE = "#116aca"
ORANGE = "#ffac56"
INK = "#112a40"
FONTS = {}


def label(d, x, y, s, size, color=WHITE, bold=False, anchor="la"):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(FONT + ("-Bold" if bold else "") + ".ttf", size)
    d.text((x, y), s, fill=color, font=FONTS[key], anchor=anchor)


def landscape():
    rng = np.random.default_rng(27)
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    for y in range(H):
        t = min(1, y / 205)
        color = (
            (83 + 133 * t, 152 + 84 * t, 201 + 47 * t)
            if y < 205
            else (
                203 + 44 * (y - 205) / 515,
                225 + 25 * (y - 205) / 515,
                240 + 14 * (y - 205) / 515,
            )
        )
        d.line((0, y, W, y), fill=tuple(map(int, color)))
    ground = img.crop((0, 205, W, H))
    for h, rock, snow in [
        (104, "#91b4cd", "#eaf5ff"),
        (140, "#668eae", "#cee3f1"),
        (174, "#416d8b", "#91b6ce"),
    ]:
        for x in range(-160, 1200, 120):
            peak = h + rng.integers(-40, 32)
            d.polygon([(x - 140, 205), (x, peak), (x + 165, 205)], rock)
            d.polygon(
                [
                    (x - 140, 205),
                    (x, peak),
                    (x + 53, peak + (205 - peak) * 0.32),
                    (x + 5, peak + 18),
                    (x + 12, peak + 39),
                    (x - 14, peak + 31),
                    (x - 45, peak + 65),
                ],
                snow,
            )
    img.paste(ground, (0, 205))
    return img


def frame(bg, n, trial, i):
    img = bg.copy()
    d = ImageDraw.Draw(img)
    f, gps, plans, ref = trial
    t, x, y = f[i, :3]

    def project(a, b, z=0):
        scale = 690 / max(1, a - x + 7)
        return (450 + (y - b) * scale, 205 + (3.7 - z) * scale)

    def line(a, b, c, w):
        d.line([a, b], fill=c, width=w)

    def dot(p, r, color):
        a, b = p
        d.ellipse((a - r, b - r, a + r, b + r), fill=color)

    # Positions in a slope-aligned schematic camera. Markers have no collision geometry.
    for b in range(-84, 85, 4):
        line(project(x - 2, b), project(x + 180, b), "#cfdfed", 1)
    for a in range(int(x) + 160, int(x) - 3, -1):
        if a % 10 == 0:
            line(project(a, -80), project(a, 80), "#b3cfe2", 2)
        if a % 15 == 0:
            for b in range(-65, 66, 15):
                p = project(a, b)
                if -5 < p[0] < 925:
                    line(
                        p, project(a, b, 0.56), "#7091a9", max(1, int(12 / (a - x + 7)))
                    )
                    line(
                        project(a, b, 0.56),
                        project(a, b, 0.75),
                        "#fc8045",
                        max(2, int(23 / (a - x + 7))),
                    )
    if i:
        for side in [-0.2, 0.2]:
            pts = [project(a, b + side) for a, b in f[: i + 1, 1:3] if a > x - 2.7]
            if len(pts) > 1:
                d.line(pts, fill="#709cb9", width=4)
    j = i // 4
    path = f[4 * j, 1:3] + plans[j]
    p = [project(*q) for q in [f[4 * j, 1:3], *path]]
    d.line(p, fill=BLUE, width=4)
    for k, q in enumerate(p[1:]):
        dot(q, 10 if k == 1 else 6, WHITE)
        dot(q, 7 if k == 1 else 4, "#ff7830" if k == 1 else BLUE)
    yaw, lean = map(radians, f[i, 8:10])

    def body(dx, dy, h):
        return project(
            x + dx * cos(yaw) - dy * sin(yaw), y + dx * sin(yaw) + dy * cos(yaw), h
        )

    def link(a, b, c, w):
        line(a, b, c, w)
        for pt in [a, b]:
            dot(pt, w / 2, c)

    # Two skis and one stylized torso. Limbs are decorative.
    for v in [-0.2, 0.2]:
        link(body(-0.85, v, 0), body(0.85, v, 0), INK, 12)
        line(body(-0.8, v, 0), body(0.75, v, 0), "#47bebe", 5)
        link(body(0, v, 0.08), body(0.14, v, 0.44), INK, 16)
        link(body(0.14, v, 0.44), body(-0.08, v * 0.55, 0.72), INK, 19)
    hip = body(-0.08, 0, 0.72)
    shoulder = body(0.02, 0.66 * sin(lean), 0.72 + 0.66 * cos(lean))
    link(hip, shoulder, "#d74923", 40)
    for v in [-1, 1]:
        hand = body(0.32, 0.66 * sin(lean) + 0.49 * v, 1.0)
        line(hand, body(-0.75, 0.67 * v, 0), INK, 3)
        link(shoulder, hand, "#fc692d", 15)
        dot(hand, 8, INK)
    dot(body(0.07, 0.83 * sin(lean), 0.72 + 0.83 * cos(lean)), 18, INK)
    d.rounded_rectangle((24, 22, 590, 102), 14, fill=INK)
    label(
        d, 43, 34, f"RUN {n}    /    CLOSED LOOP     •     {t:04.1f} s", 19, MINT, True
    )
    label(
        d, 43, 65, "Simulated skier   /   12° open slope   /   5 updates per second", 16
    )
    d.rounded_rectangle((24, 633, 883, 702), 14, fill=INK)
    for a, title, val in [
        (44, "Horizontal speed", f"{np.linalg.norm(f[i, 4:6]):.1f} m/s"),
        (243, "Lean  (+ left)", f"{f[i, 9]:+.1f}°"),
        (421, "Brake request", f"{f[i, 7]:.0%}"),
    ]:
        label(d, a, 641, title, 14, "#b8cddd")
        label(d, a, 661, val, 23, WHITE, True)
    dot((624, 655), 6, "#569efa")
    dot((624, 681), 6, "#ff7830")
    label(d, 640, 644, "Four predicted positions", 16)
    label(d, 640, 670, "2 s steering target", 16)
    label(
        d,
        43,
        109,
        "History   ·   " + ("GPS + simulation" if i < 80 else "simulation only"),
        16,
        INK,
        True,
    )
    d.rectangle((910, 0, W, H), fill=INK)
    label(d, 934, 30, "PATH COMPARISON", 21, WHITE, True)
    label(d, 934, 65, "Same start   /   forward ↑   /   left ←", 16, "#bccee1")

    origin = 1180 if n == "5" else 1010

    def top(q):
        return (origin - 2.3 * q[1], 505 - 2.3 * q[0])

    for a in range(0, 161, 20):
        line((930, top([a, 0])[1]), (1260, top([a, 0])[1]), "#224158", 1)
    for b in range(-100, 101, 20):
        if not 930 < top([0, b])[0] < 1260:
            continue
        line(top([0, b]), top([160, b]), "#224158", 1)
    u = i // 20
    real = gps[u] + (gps[min(u + 1, 10)] - gps[u]) * (i % 20) / 20
    for points, init, delta, color in [
        (gps[: u + 1], real, ref[u] + gps[u], MINT),
        (f[: i + 1, 1:3], f[i, 1:3], path, ORANGE),
    ]:
        d.line([top(q) for q in [*points, init]], fill=color, width=4)
        dot(top(init), 6, color)
        for q in delta:
            dot(top(q), 3, color)
    line((934, 530), (980, 530), WHITE, 2)
    label(d, 989, 520, "20 m", 14)
    for a, c, s in [
        (554, MINT, "Recorded GPS  ·  1 Hz"),
        (584, ORANGE, "Simulated motion  ·  5 Hz plans"),
    ]:
        line((934, a + 10), (958, a + 10), c, 4)
        label(d, 969, a, s, 16, c)
    label(d, 934, 625, "Dots show forecasts from each history.", 15)
    label(d, 934, 655, "GPS after launch is for comparison only.", 15, "#bcd4e5")
    label(d, 934, 679, "Whistler start  /  synthetic terrain", 15, "#bcd4e5")
    return img


def render():
    trials = json.loads((DEST / "runs.json").read_text())
    bg = landscape()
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
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(DEST / "skier.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n in ["5", "4"]:
            trial = [
                np.array(trials[n][key])
                for key in ["frames", "gps", "plans", "recorded"]
            ]
            for i in range(201):
                img = frame(bg, n, trial, i)
                if i == 130:
                    img.save(DEST / f"run{n}.png")
                proc.stdin.write(img.tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    render()
