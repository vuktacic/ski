"""Run with python -m signals.radius from the project root."""

from local_paths import ANNOTATIONS
from math import atan2, hypot, pi
import json
from signals.turn_lab import sample

gps, _ = sample()
marks = json.loads((ANNOTATIONS / "run2-transitions.json").read_text())[
    "rounded_seconds"
]
for start, end in zip(marks, marks[1:]):
    points = [p for p in gps if start <= round(p["t"]) <= end]
    distance = angle = 0
    for a, b in zip(points, points[1:]):
        distance += (
            (hypot(a["u"], a["v"]) + hypot(b["u"], b["v"])) / 2 * (b["t"] - a["t"])
        )
        angle += atan2(
            b["u"] * a["v"] - b["v"] * a["u"], a["u"] * b["u"] + a["v"] * b["v"]
        )
    print(
        start,
        end,
        round(distance, 1),
        round(angle * 180 / pi, 1),
        round(distance / abs(angle), 1) if angle else "inf",
    )
