"""python -m signals.compare · reproduce the plotted samples at each offset."""

from local_paths import ANNOTATIONS
import json
from math import degrees, atan2
from signals.turn_lab import sample

marks = json.loads((ANNOTATIONS / "run2-transitions.json").read_text())[
    "rounded_seconds"
]
gps, _ = sample()


def bearing(a, b, t):
    d = b["t"] - a["t"]
    s = (t - a["t"]) / d

    def derivative(x, v):
        return (
            6 * s * (1 - s) * (b[x] - a[x]) / d
            + (1 - s) * (1 - 3 * s) * a[v]
            + s * (3 * s - 2) * b[v]
        )

    return degrees(atan2(derivative("x", "u"), derivative("y", "v")))


for offset in [None, 0, 1, 2, 3]:
    kept = [
        p
        for i, p in enumerate(gps)
        if offset is None or i in (0, 20) or i % 4 == offset
    ]
    h = [
        bearing(a, b, p["t"])
        for a, b in zip(kept, kept[1:])
        for p in gps
        if a["t"] <= p["t"] < b["t"]
    ]
    h.append(bearing(*kept[-2:], gps[-1]["t"]))
    extrema = [
        i + 73
        for i, (a, b, c) in enumerate(zip(h, h[1:], h[2:]))
        if (b - a) * (c - b) < 0
    ]
    crossings = [
        round(i + 72 - a / (b - a), 1)
        for i, (a, b) in enumerate(zip(h, h[1:]))
        if a * b < 0
    ]
    print(offset, extrema, crossings)
    if offset is None:
        assert extrema == marks
