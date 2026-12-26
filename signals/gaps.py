"""Run from repo root with python -m signals.gaps. No data is written."""

from math import radians, cos, sin, hypot
from statistics import median
from sensor_audit import recordings, intervals


def velocity(row):
    angle = radians(row["bearing"])
    return row["speed"] * sin(angle), row["speed"] * cos(angle)


def errors(rows):
    a, b = rows[0], rows[-1]
    dt = intervals(rows)
    if any(not 0.8 <= t <= 1.2 for t in dt) or min(a["speed"], b["speed"]) < 5:
        return
    duration = sum(dt)

    # Local east/north coordinates relative to the first fix, in metres.
    def xy(row):
        return (
            6371000
            * radians(row["longitude"] - a["longitude"])
            * cos(radians(a["latitude"])),
            6371000 * radians(row["latitude"] - a["latitude"]),
        )

    u, v = velocity(a), velocity(b)
    for row in rows[1:-1]:
        t = (row["seconds_elapsed"] - a["seconds_elapsed"]) / duration
        straight = [t * d - actual for d, actual in zip(xy(b), xy(row))]
        # Cubic Hermite interpolation matches positions and velocities at both ends.
        curved = [
            (3 * t * t - 2 * t**3) * d
            + duration * t * (1 - t) * ((1 - t) * p - t * q)
            - actual
            for d, actual, p, q in zip(xy(b), xy(row), u, v)
        ]
        yield hypot(*straight), hypot(*curved)


if __name__ == "__main__":
    runs = [s["LocationGps"] for _, s in recordings()]
    for n in (2, 4, 6):
        pairs = [
            e
            for run in runs
            for i in range(len(run) - n)
            for e in errors(run[i : i + n + 1])
        ]
        print(
            n,
            "s,",
            len(pairs),
            "predictions, median errors (straight, curved) in m:",
            *(round(median(series), 2) for series in zip(*pairs)),
        )
