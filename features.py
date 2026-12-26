"""Build matched training examples for the Slopes midpoint feature comparison."""

import json
from itertools import product, pairwise
from math import atan2, hypot, isfinite
from pathlib import Path
from statistics import mean, pstdev, median, quantiles

from reconstruct import (
    archives,
    example,
    interpolate,
    runs,
    sessions,
    velocity,
    windows,
)

ROOT = Path("internal-docs/reconstruction")
CORE = ["duration", "forward", "left", "speed", "end_forward", "end_left"]
TERRAIN = [[], ["dz"], ["dz", "descent_angle"]]
CONTEXT = [
    "before_dt",
    "before_forward",
    "before_left",
    "after_dt",
    "after_forward",
    "after_left",
]


def make_row(points, i):
    """Use P,A,_,B,N. Only the residual label reads the hidden fix."""
    if i == 0 or i + 3 >= len(points):
        return
    p, a, _, b, n = points[i - 1 : i + 4]
    before, after = a[0] - p[0], n[0] - b[0]
    if not all(0.8 <= dt <= 2.2 for dt in (before, after)):
        return
    if not all(q[5] >= 5 and 0 <= q[4] < 360 for q in (p, n)):
        return
    core, [(t, x, y, u, v)] = example(points[i : i + 3])
    T, dx, dy, speed, vx, vy = core
    dz = b[3] - a[3]
    rotate = velocity(a).conjugate() / speed
    prev, nxt = velocity(p) * rotate, velocity(n) * rotate
    features = core + [
        dz,
        atan2(-dz, hypot(dx, dy)),
        before,
        prev.real,
        prev.imag,
        after,
        nxt.real,
        nxt.imag,
    ]
    pos, _ = interpolate(complex(dx, dy), speed, complex(vx, vy), T, t)
    vel = speed + (complex(vx, vy) - speed) * t / T
    baseline = [pos.real, pos.imag, vel.real, vel.imag]
    residual = [obs - est for obs, est in zip([x, y, u, v], baseline)]
    if not all(map(isfinite, features + residual)):
        raise ValueError("Nonfinite sample")
    return dict(features=features, baseline=baseline, residual=residual, query_time=t)


def flags(points):
    # Broad exploratory guardrails. Keep flagged examples for separate review.
    reasons = []
    if any(q[5] > 45 for q in points):
        reasons.append("speed")
    if any(abs(b[3] - a[3]) > 20 * (b[0] - a[0]) for a, b in pairwise(points)):
        reasons.append("altitude_step")
    return reasons


def main():
    split = json.loads((ROOT / "split.json").read_text())
    rows = []
    total = 0
    flagged = []
    for path in archives():
        for meta, tracks in sessions(path):
            day = meta.get("start")[:10]
            if split[day] != "train":
                continue
            for run, (_, points) in enumerate(runs(meta, tracks["GPS"])):
                for i, _ in windows(points, 2):
                    total += 1
                    row = make_row(points, i)
                    if row:
                        record = dict(
                            day=day,
                            session=meta.get("identifier"),
                            run=run,
                            index=i,
                            **row,
                        )
                        reasons = flags(points[i - 1 : i + 4])
                        if reasons:
                            flagged.append(dict(reasons=reasons, **record))
                        else:
                            rows.append(record)
    (ROOT / "flagged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in flagged))
    print("flagged", len(flagged))
    names = CORE + TERRAIN[-1] + CONTEXT
    variants = {
        label + suffix: CORE + height + context
        for (label, height), (suffix, context) in product(
            zip("ABC", TERRAIN), [("", []), ("+context", CONTEXT)]
        )
    }
    cols = list(zip(*(r["features"] for r in rows)))
    mu = list(map(mean, cols))
    sd = [pstdev(c) or 1 for c in cols]
    info = dict(columns=names, variants=variants, mean=mu, std=sd)
    (ROOT / "schema.json").write_text(json.dumps(info, indent=2))
    with (ROOT / "midpoints.jsonl").open("w") as out:
        for row in rows:
            row["normalized"] = [
                (x - m) / s for x, m, s in zip(row["features"], mu, sd)
            ]
            out.write(json.dumps(row) + "\n")
    print(len(rows), total, len(set(r["day"] for r in rows)))
    for i in (0, 2):
        d = [hypot(*r["residual"][i : i + 2]) for r in rows]
        print(
            "position" if not i else "velocity vector",
            median(d),
            quantiles(d, n=10)[8],
            max(d),
        )
    print(
        "max midpoint offset",
        max(abs(r["query_time"] - r["features"][0] / 2) for r in rows),
    )


if __name__ == "__main__":
    main()
