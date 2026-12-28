"""Encode an autonomous Blender replay with telemetry and map attribution."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CREDIT = (
    "Modified terrain under the Open Government Licence – Metro Vancouver and "
    "Open Government Licence – Canada   ·   © OpenStreetMap contributors, ODbL"
)


@lru_cache(maxsize=32)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def overlay(img, frames, i, track, guard, arrival, title):
    """Coordinates in a 960 by 540 design grid."""
    w = img.width
    scale = w / 960
    d = ImageDraw.Draw(img, "RGBA")

    def text(x, y, s, size, bold=False, fill="#fafcfc", anchor="lm"):
        d.text(
            (x * scale, y * scale),
            s,
            font=font(round(size * scale), bold),
            fill=fill,
            anchor=anchor,
        )

    def panel(bounds, r=9):
        d.rounded_rectangle(
            tuple(round(z * scale) for z in bounds),
            radius=round(r * scale),
            fill=(6, 24, 37, 208),
        )

    mint = "#65edd0"
    f = frames[i]
    if f[0] < 5:
        panel((20, 20, 291, 88))
        text(35, 40, "CYPRESS    /    AUTONOMOUS", 12, True, mint)
        text(35, 65, title, 21, True)
    panel((807, 20, 940, 162))
    text(821, 37, "LINE", 11, True, mint)
    text(925, 37, "N ↑", 11, True, anchor="rm")
    if i:
        d.line(track[: i + 1], fill=mint, width=max(2, round(scale * 2)))
    x, y = track[i]
    r = 4 * scale
    d.ellipse(
        (x - r, y - r, x + r, y + r),
        fill="#ff874a",
        outline="white",
        width=max(1, round(scale)),
    )
    panel((20, 449, 940, 502))
    finished = arrival is not None and f[0] >= arrival
    text(36, 476, f"{int(f[0] // 60):02d}∶{f[0] % 60:04.1f}", 17, True)
    text(140, 476, f"{np.linalg.norm(f[4:6]) * 3.6:4.1f} km/h", 17, True)
    text(282, 476, f"{f[3]:,.0f} m elevation", 15)
    text(476, 476, f"{frames[0, 3] - f[3]:.0f} m drop", 15)
    text(643, 476, "BASE" if finished else "DESCENT", 12, True, mint)
    text(
        922,
        476,
        "Clearance override" if guard else "Model + terrain",
        14,
        True,
        "#ffbe73" if guard else mint,
        "rm",
    )
    panel((0, 513, 960, 540), 0)
    text(480, 526, CREDIT, 11, anchor="mm")
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--title", default="Black Mountain")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--still", type=int)
    args = parser.parse_args()
    data = json.loads(args.run.read_text())
    f = np.array(data["frames"])
    if not np.allclose(np.diff(f[:, 0]), 0.05):
        raise ValueError("Expected frames at 20 Hz")
    folder = args.run.parent / args.run.stem
    src = folder / f"descent-{args.width}-{args.samples}"
    xy = f[:, 1:3] * [1, -1]
    track = (xy - (xy.max(0) + xy.min(0)) / 2) * (94 / np.ptp(xy, axis=0).max()) + [
        873,
        100,
    ]
    track = list(map(tuple, track * args.width / 960))
    guards = set(data["guard_ticks"])

    def draw(i):
        with Image.open(src / f"{i:04d}.png") as im:
            img = im.convert("RGB")
        return overlay(
            img,
            f,
            i,
            track,
            i // 4 in guards,
            data["metrics"].get("arrival_s"),
            args.title,
        )

    if args.still is not None:
        draw(args.still).save(folder / "poster.jpg", quality=94)
        return
    target = folder / "descent.mp4"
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
        f"{args.width}x{args.width * 9 // 16}",
        "-r",
        "20",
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
        for i in range(len(f)):
            proc.stdin.write(draw(i).tobytes())
    if proc.returncode:
        raise RuntimeError("Encoding failed")
    temp.replace(target)


if __name__ == "__main__":
    main()
