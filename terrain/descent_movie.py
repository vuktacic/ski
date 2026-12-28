"""Encode a 20 Hz Blender run with a small altitude profile and end credits."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 20
INK = (11, 22, 32)
ORANGE = "#ff7037"
WHITE = "#fbfbf9"
CREDITS = (
    "Modified terrain contains information licensed under the",
    "Open Government Licence – Metro Vancouver and the Open Government Licence – Canada.",
    "Map data © OpenStreetMap contributors, ODbL.  Snow, trees and skier are illustrative.",
)


@lru_cache(maxsize=32)
def font(size, style="Regular"):
    return ImageFont.truetype(f"LiberationSans-{style}.ttf", size)


def profile(frames):
    """Horizontal distance and simulated elevation in local graphic coordinates."""
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(frames[:, 1:3], axis=0), axis=1))]
    z = frames[:, 3]
    x = 133 + 127 * arc / max(arc[-1], 1e-6)
    y = 67 + 27 * (z.max() - z) / max(np.ptp(z), 1e-6)
    return np.column_stack((x, y))


def ease(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


class Graphics:
    """Local corner typography, kept off the skier and out of the clean master."""

    def __init__(self, frames, title, width):
        self.frames = frames
        self.title = title
        self.width = width
        self.track = profile(frames)
        self.size = (round(width * 390 / 960), round(width * 128 / 960))
        # Let the snow show through. Both edges disappear into the frame.
        y, x = np.mgrid[0:128, 0:390]
        alpha = (
            np.cos(np.clip((x - 205) / 185, 0, 1) * np.pi / 2) ** 2
            * np.sin(np.pi * y / 256) ** 1.5
        )
        self.shade = Image.new("RGBA", (390, 128), INK)
        self.shade.putalpha(Image.fromarray((alpha * 189).astype("uint8")))
        self.shade = self.shade.resize((1170, 384))

    def draw(self, img, i):
        f = self.frames[i]
        t = f[0]
        scale = 3
        layer = Image.new("RGBA", (390 * scale, 128 * scale))
        d = ImageDraw.Draw(layer)

        def text(x, y, s, size, style="Regular", color=WHITE, anchor="ls"):
            d.text(
                (x * scale, y * scale),
                s,
                font=font(size * scale, style),
                fill=color,
                anchor=anchor,
            )

        if t < 3.5:
            opacity = ease(t / 0.45) * ease((3.5 - t) / 0.5)
            d.rectangle((33 * scale, 55 * scale, 53 * scale, 57 * scale), fill=ORANGE)
            text(60, 60, "C Y P R E S S    /    B C", 11, "Bold")
            text(31, 95, self.title, 34, "Bold")
        else:
            opacity = ease((t - 3.5) / 0.5) * ease((self.frames[-1, 0] - t) / 0.55)
            speed = np.linalg.norm(f[4:6]) * 3.6
            text(78, 95, f"{speed:.0f}", 41, "BoldItalic", anchor="rs")
            text(85, 94, "km/h", 13, "Bold")
            # Show the already travelled part in white and the remaining grade in grey.
            track = self.track * scale
            for segment, color in (
                (track[i:], (255, 255, 255, 120)),
                (track[: i + 1], WHITE),
            ):
                if len(segment) > 1:
                    d.line(list(map(tuple, segment)), fill=color, width=5)
            x, y = track[i]
            r = 4 * scale
            d.ellipse(
                (x - r, y - r, x + r, y + r), fill=ORANGE, outline=WHITE, width=scale
            )
            text(260, 72, f"{f[3]:,.0f} m", 14, "Bold", anchor="rs")
        shadow = Image.new("RGBA", layer.size, INK)
        shadow.putalpha(
            layer.getchannel("A")
            .filter(ImageFilter.GaussianBlur(4))
            .point(lambda v: v * 0.55)
        )
        tile = Image.alpha_composite(
            Image.alpha_composite(self.shade, shadow), layer
        ).resize(self.size, Image.Resampling.LANCZOS)
        if opacity < 1:
            tile.putalpha(tile.getchannel("A").point(lambda a: round(a * opacity)))
        img.paste(tile, (0, img.height - tile.height), tile)
        return img

    def end_card(self):
        scale = self.width / 960
        card = Image.new("RGB", (self.width, self.width * 9 // 16), INK)
        d = ImageDraw.Draw(card)

        def line(y, s, size, style="Regular", color=WHITE):
            d.text(
                (self.width / 2, y * scale),
                s,
                font=font(round(size * scale), style),
                anchor="mm",
                fill=color,
            )

        line(164, "C Y P R E S S    /    B C", 14, "Bold", ORANGE)
        line(211, self.title, 40, "Bold")
        line(258, "Autonomous simulation", 19)
        for i, s in enumerate(CREDITS):
            line(347 + 22 * i, s, 14, color="#c1cbd2")
        return card


def encode(target, images, width):
    temp = target.with_suffix(".part.mp4")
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
        f"{width}x{width * 9 // 16}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for img in images:
            proc.stdin.write(img.tobytes())
    if proc.returncode:
        raise RuntimeError("Encoding failed")
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--title", default="Black Mountain")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--still", type=int)
    parser.add_argument(
        "--clean", action="store_true", help="Keep the entire ride free of graphics"
    )
    args = parser.parse_args()
    frames = np.array(json.loads(args.run.read_text())["frames"])
    if not np.allclose(np.diff(frames[:, 0]), 1 / FPS):
        raise ValueError("Expected frames at 20 Hz")
    folder = args.run.parent / args.run.stem
    src = folder / f"descent-{args.width}-{args.samples}"
    graphics = Graphics(frames, args.title, args.width)

    def draw(i):
        with Image.open(src / f"{i:04d}.png") as im:
            img = im.convert("RGB")
        return img if args.clean else graphics.draw(img, i)

    def movie():
        for i in range(len(frames)):
            yield draw(i)
        card = graphics.end_card()
        for _ in range(5 * FPS):
            yield card

    if args.still is not None:
        draw(args.still).save(folder / "poster.jpg", quality=94)
        return
    encode(folder / ("clean.mp4" if args.clean else "descent.mp4"), movie(), args.width)


if __name__ == "__main__":
    main()
