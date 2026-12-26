"""Prepare masked Slopes windows and benchmark deterministic motion reconstruction."""

from local_paths import RECONSTRUCTION
from collections import Counter
from itertools import pairwise
import json
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from audit import sessions, runs


def archives():
    for path in sorted(Path("data").glob("*.zip")):
        with ZipFile(path) as z:
            if any(name.endswith(".slopes") for name in z.namelist()):
                yield path


def displacement(a, b):
    return complex(
        6371000 * radians(b[2] - a[2]) * cos(radians(a[1])),
        6371000 * radians(b[1] - a[1]),
    )


def velocity(p):
    return p[5] * complex(sin(radians(p[4])), cos(radians(p[4])))


def angle(a, b):
    z = a.conjugate() * b
    return abs(degrees(atan2(z.imag, z.real)))


def interpolate(d, u, v, T, t):
    """Cubic Hermite displacement and velocity at time t, with origin at t=0."""
    s = t / T
    x = s * s * (3 - 2 * s) * d + T * s * (1 - s) * ((1 - s) * u - s * v)
    speed = 6 * s * (1 - s) * d / T + (1 - s) * (1 - 3 * s) * u + s * (3 * s - 2) * v
    return x, speed


def windows(points, n):
    for i in range(len(points) - n):
        w = points[i : i + n + 1]
        if all(p[5] >= 5 and 0 <= p[4] < 360 for p in w) and all(
            0.8 <= b[0] - a[0] <= 1.2 for a, b in pairwise(w)
        ):
            yield i, w


def example(w):
    # Rotate the first velocity onto the positive real axis (forward, left).
    a, b = w[0], w[-1]
    rotate = velocity(a).conjugate() / abs(velocity(a))
    d, u, v = displacement(a, b) * rotate, velocity(a) * rotate, velocity(b) * rotate
    T = b[0] - a[0]
    samples = []
    for p in w[1:-1]:
        t = p[0] - a[0]
        x, y = displacement(a, p) * rotate, velocity(p) * rotate
        samples.append([t, x.real, x.imag, y.real, y.imag])
    return [T, d.real, d.imag, u.real, v.real, v.imag], samples


def errors(inputs, targets):
    T, x, y, u, vx, vy = inputs
    d, v = complex(x, y), complex(vx, vy)
    for t, fx, fy, ux, uy in targets:
        pos, vel = complex(fx, fy), complex(ux, uy)
        for key, (p, w) in [
            ("linear", (d * t / T, d / T)),
            ("cubic", interpolate(d, u, v, T, t)),
            ("velocity", (None, u + (v - u) * t / T)),
        ]:
            yield (
                key,
                (
                    abs(p - pos) if p is not None else None,
                    angle(w, vel) if abs(w) > 1e-8 else None,
                    abs(abs(w) - abs(vel)),
                ),
            )


def main():
    tracks = [
        (m.get("start")[:10], m, t["GPS"])
        for path in archives()
        for m, t in sessions(path)
    ]
    days = sorted({day for day, _, _ in tracks})
    if len(days) != 20:
        raise ValueError("Review frozen day split for changed exports")
    split = {
        day: "train" if i < 14 else "validation" if i < 17 else "test"
        for i, day in enumerate(days)
    }
    folder = (RECONSTRUCTION)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "split.json"
    if manifest.exists() and json.loads(manifest.read_text()) != split:
        raise ValueError("Changed dates would invalidate the frozen split")
    manifest.write_text(json.dumps(split, indent=2))
    gaps, counts = Counter(), Counter()
    checks = []
    scores = {
        (n, key): [] for n in [2, 4, 6] for key in ["linear", "cubic", "velocity"]
    }
    with (folder / "train.jsonl").open("w") as out:
        for session, (day, meta, rows) in enumerate(tracks):
            if split[day] != "train":
                continue
            for run, (_, points) in enumerate(runs(meta, rows)):
                for a, b in pairwise(points):
                    dt = b[0] - a[0]
                    if min(a[5], b[5]) < 5 or dt <= 0:
                        continue
                    gaps[round(dt) if dt < 6.5 else "7+"] += 1
                    if 0.8 <= dt <= 1.2 and all(0 <= p[4] < 360 for p in (a, b)):
                        obs = displacement(a, b) / dt
                        avg = (velocity(a) + velocity(b)) / 2
                        if abs(obs) and abs(avg):
                            checks.append(
                                (angle(obs, avg), abs(obs) / ((a[5] + b[5]) / 2))
                            )
                for n in [2, 4, 6]:
                    for i, w in windows(points, n):
                        inp, target = example(w)
                        counts[n] += 1
                        out.write(
                            json.dumps(
                                dict(
                                    day=day,
                                    session=session,
                                    run=run,
                                    index=i,
                                    inputs=inp,
                                    targets=target,
                                )
                            )
                            + "\n"
                        )
                        for key, e in errors(inp, target):
                            scores[n, key].append(e)
    print("Rounded moving steps", gaps, "total", sum(gaps.values()))
    print("Field check", len(checks), [median(q) for q in zip(*checks)])
    print("Windows", counts)
    for key, values in scores.items():
        print(
            key,
            len(values),
            [
                round(median(v for v in q if v is not None), 3)
                if any(v is not None for v in q)
                else None
                for q in zip(*values)
            ],
        )


if __name__ == "__main__":
    main()


def polar_velocity(start, end, fraction):
    """Blend speeds and shortest signed turn between nonzero complex velocities."""
    from cmath import phase, rect

    if not start or not end:
        raise ValueError("Heading is undefined at zero speed")
    speed = abs(start) + fraction * (abs(end) - abs(start))
    return rect(speed, phase(start) + fraction * phase(end * start.conjugate()))
