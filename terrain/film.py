"""Label rendered frames and encode the flyover. Run: python -m terrain.film [NAME ...]

With names: label stills. Without: label the flyover frames and write flyover.mp4.
The scale bar and compass are computed from each frame's camera, not placed by eye.
"""

import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from terrain import OUT
from terrain.path import FPS, FRAMES
from terrain.surface import Terrain

SENSOR = 36.0  # mm, horizontal
# Local east, north near each summit. Exact spot and height come from the survey.
PEAKS = {"Mount Strachan": (495, 1409), "Black Mountain": (-1366, -688), "Hollyburn Mountain": (1211, -5)}
LINES = (
    "Ground: airborne lidar, true scale. Tree positions and heights: same lidar.",
    "Snow, tree shapes, light and haze are illustrative. Mountains beyond the resort: 30 m national terrain.",
)
CREDIT = (
    "Contains information licensed under the Open Government Licence – Metro Vancouver"
    " and the Open Government Licence – Canada."
)


def font(size, bold=False):
    name = "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/liberation/{name}", size)


class Camera:
    """Pinhole model matching terrain.scene.aim: no roll, horizontal sensor fit."""

    def __init__(self, position, target, lens, width, height):
        self.p = np.array(position, float)
        f = np.array(target, float) - self.p
        self.forward = f / np.linalg.norm(f)
        right = np.cross(self.forward, (0, 0, 1))
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.focal = lens / SENSOR * width
        self.centre = (width / 2, height / 2)

    @property
    def heading(self):
        """Degrees clockwise from grid north."""
        return math.degrees(math.atan2(self.forward[0], self.forward[1])) % 360

    def project(self, point):
        d = np.asarray(point, float) - self.p
        depth = d @ self.forward
        if depth <= 0:
            return None
        return (
            self.centre[0] + self.focal * (d @ self.right) / depth,
            self.centre[1] - self.focal * (d @ self.up) / depth,
            depth,
        )

    def hit(self, ground, direction=None, reach=8000):
        """Distance to the first terrain intersection along a ray, or None."""
        direction = self.forward if direction is None else direction
        s = np.arange(5, reach, 5.0)
        q = self.p + s[:, None] * direction
        with np.errstate(invalid="ignore"):
            below = np.flatnonzero(q[:, 2] <= ground.height(q[:, 0], q[:, 1]))
        return float(s[below[0]]) if len(below) else None

    def sees(self, ground, point):
        d = np.asarray(point, float) - self.p
        distance = np.linalg.norm(d)
        first = self.hit(ground, d / distance, distance - 40) if distance > 60 else None
        return first is None


def summit(ground, near, radius=60):
    x, y = np.meshgrid(np.arange(near[0] - radius, near[0] + radius + 1.0), np.arange(near[1] - radius, near[1] + radius + 1.0))
    z = ground.height(x, y)
    i = np.nanargmax(z)
    return x.ravel()[i], y.ravel()[i], z.ravel()[i]


def nice(length):
    """Largest 1, 2 or 5 times a power of ten not above length."""
    power = 10 ** math.floor(math.log10(length))
    return next(k * power for k in (5, 2, 1) if k * power <= length)


def label(image, camera, ground, peaks):
    w, h = image.size
    u = h / 1080
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size)
    d = ImageDraw.Draw(layer)
    white, soft, shade = (255, 255, 255, 240), (255, 255, 255, 205), (8, 16, 28, 150)

    band = np.zeros((h, 1), np.uint8)
    tall = int(190 * u)
    band[-tall:, 0] = np.linspace(0, 185, tall)
    dark = Image.new("RGBA", base.size, (6, 12, 22, 0))
    dark.putalpha(Image.fromarray(band).resize(base.size))
    layer.alpha_composite(dark)

    def text(xy, s, size, fill=white, bold=False, anchor="la"):
        d.text(xy, s, font=font(round(size * u), bold), fill=fill, anchor=anchor, stroke_width=max(1, round(1.2 * u)), stroke_fill=shade)

    left, bottom = 56 * u, h - 48 * u
    text((left, 46 * u), "Cypress Mountain", 40, bold=True)
    text((left, 94 * u), "Terrain reconstruction, West Vancouver BC", 22, soft)
    text((left, bottom), CREDIT, 17, soft, anchor="ls")
    for i, line in enumerate(reversed(LINES)):
        text((left, bottom - (28 + 26 * i) * u), line, 19, anchor="ls")

    distance = camera.hit(ground)
    if distance:
        metres = nice(330 * u * distance / camera.focal)
        long = metres * camera.focal / distance
        x1, y = w - 56 * u, bottom - 8 * u
        d.line([(x1 - long, y), (x1, y)], fill=white, width=max(2, round(3 * u)))
        for x in (x1 - long, x1):
            d.line([(x, y - 9 * u), (x, y + 9 * u)], fill=white, width=max(2, round(3 * u)))
        text((x1, y - 18 * u), f"{metres:,.0f} m at frame centre", 20, anchor="rs")

    cx, cy, r = w - 104 * u, 104 * u, 46 * u
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(8, 16, 28, 110), outline=soft, width=max(1, round(2 * u)))
    a = math.radians(-camera.heading)
    tip = np.array([math.sin(a), -math.cos(a)])
    side = np.array([-tip[1], tip[0]])
    c = np.array([cx, cy])
    d.polygon([tuple(c + tip * r * 0.62), tuple(c + side * r * 0.2), tuple(c - side * r * 0.2)], fill=(238, 92, 70, 255))
    d.polygon([tuple(c - tip * r * 0.62), tuple(c + side * r * 0.2), tuple(c - side * r * 0.2)], fill=soft)
    n = c + tip * r * 1.36
    text(tuple(n), "N", 21, bold=True, anchor="mm")

    for name, point in peaks.items():
        top = (point[0], point[1], point[2] + 12)
        seen = camera.project(top)
        if not seen or not (160 * u < seen[0] < w - 240 * u and 175 * u < seen[1] < h - 260 * u):
            continue
        if not camera.sees(ground, top):
            continue
        x, y = seen[:2]
        d.line([(x, y - 14 * u), (x, y - 66 * u)], fill=soft, width=max(1, round(2 * u)))
        text((x, y - 96 * u), name, 23, bold=True, anchor="ms")
        text((x, y - 73 * u), f"{point[2]:,.0f} m", 20, soft, anchor="ms")
    return Image.alpha_composite(base, layer).convert("RGB")


def main():
    ground = Terrain.load()
    peaks = {name: summit(ground, near) for name, near in PEAKS.items()}
    folder = OUT / "render"

    def finish(source, target):
        view = json.loads(source.with_suffix(".json").read_text())
        image = Image.open(source)
        label(image, Camera(view["position"], view["target"], view["lens"], *image.size), ground, peaks).save(target)

    names = sys.argv[1:]
    if names:
        for name in names:
            finish(folder / f"{name}.png", folder / f"{name}-labelled.png")
        return
    frames = sorted((folder / FRAMES).glob("*.png"))
    if [int(f.stem) for f in frames] != list(range(len(frames))):
        raise SystemExit("frames are missing: finish rendering first")
    out = folder / f"{FRAMES}-labelled"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda f: finish(f, out / f.name), frames))
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(out / "%04d.png"), "-c:v", "libx264",
        "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "flyover.mp4"),
    ], check=True)
    print(f"{len(frames)} frames, {len(frames) / FPS:.1f} s: {OUT / 'flyover.mp4'}")


if __name__ == "__main__":
    main()
