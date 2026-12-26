"""python -m signals.slope_check. Training dates only."""

from reconstruct import archives, sessions, runs, windows, displacement
from math import degrees, atan2
from statistics import median, quantiles
from pathlib import Path
import json

split = json.loads(Path("internal-docs/reconstruction/split.json").read_text())
for n in (2, 6):
    angles = []
    for archive in archives():
        for meta, tracks in sessions(archive):
            if split[meta.get("start")[:10]] != "train":
                continue
            for _, points in runs(meta, tracks["GPS"]):
                for _, w in windows(points, n):
                    a, b = w[0], w[-1]
                    angles.append(degrees(atan2(a[3] - b[3], abs(displacement(a, b)))))
    print(
        n,
        len(angles),
        median(angles),
        sum(x < 0 for x in angles) / len(angles),
        sum(x == 0 for x in angles) / len(angles),
        quantiles(angles, n=10)[::8],
    )
