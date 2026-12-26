"""python -m signals.motion. Compare hidden GPS motion with Hermite replay."""

from math import atan2, cos, degrees, hypot, radians, sin
from itertools import pairwise
from statistics import median
from sensor_audit import recordings, intervals


def delta(a, b):
    return (b - a + 180) % 360 - 180


def travel(h):
    return sum(abs(delta(a, b)) for a, b in pairwise(h))


def check(rows):
    if min(p["speed"] for p in rows) < 5 or not all(
        0.8 <= d <= 1.2 for d in intervals(rows)
    ):
        return
    a, b = rows[0], rows[-1]
    duration = b["seconds_elapsed"] - a["seconds_elapsed"]
    dx = (
        6371000 * radians(b["longitude"] - a["longitude"]) * cos(radians(a["latitude"]))
    )
    dy = 6371000 * radians(b["latitude"] - a["latitude"])

    def vel(p):
        angle = radians(p["bearing"])
        return p["speed"] * sin(angle), p["speed"] * cos(angle)

    actual = [p["bearing"] for p in rows]
    angles = [actual[0]]
    errors = []
    for p in rows[1:-1]:
        t = (p["seconds_elapsed"] - a["seconds_elapsed"]) / duration
        u, v = [
            6 * t * (1 - t) * d / duration
            + (1 - t) * (1 - 3 * t) * x
            + t * (3 * t - 2) * y
            for d, x, y in zip((dx, dy), vel(a), vel(b))
        ]
        angles.append(degrees(atan2(u, v)))
        errors.append(
            (abs(delta(p["bearing"], angles[-1])), abs(p["speed"] - hypot(u, v)))
        )
    angles.append(actual[-1])
    return errors, travel(actual), travel(angles)


runs = [s["LocationGps"] for _, s in recordings()]
for n in (2, 4, 6):
    results = [
        z
        for run in runs
        for i in range(len(run) - n)
        if (z := check(run[i : i + n + 1]))
    ]
    heading, speed = zip(*(e for errs, _, _ in results for e in errs))
    print(
        n,
        len(results),
        median(heading),
        median(speed),
        sum(z[2] for z in results) / sum(z[1] for z in results),
    )
