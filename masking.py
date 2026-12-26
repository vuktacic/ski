"""Learn local sampling patterns from Slopes training runs only."""

import json
from collections import Counter
from itertools import pairwise
from audit import ZipFile, BytesIO, ElementTree, runs
from reconstruct import archives
from features import ROOT, flags


def tracks(part):
    if part not in ("train", "validation"):
        raise ValueError("Use train or validation")
    split = json.loads((ROOT / "split.json").read_text())
    for path in archives():
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith(".slopes"):
                    continue
                with ZipFile(BytesIO(z.read(name))) as act:
                    m = ElementTree.fromstring(act.read("Metadata.xml"))
                    day = m.get("start")[:10]
                    if split[day] != part:
                        continue
                    gps = [
                        tuple(map(float, line.split(b",")))
                        for line in act.read("GPS.csv").splitlines()
                    ]
                for _, p in runs(m, gps):
                    yield day, p


def usable(points):
    return all(5 <= p[5] <= 45 and 0 <= p[4] < 360 for p in points) and not flags(
        points
    )


def patterns(training):
    counts = Counter()
    for _, points in training:
        for i in range(len(points) - 3):
            four = points[i : i + 4]
            if not usable(four):
                continue
            dt = [b[0] - a[0] for a, b in pairwise(four)]
            key = tuple(map(round, dt))
            if (
                key[1] >= 2
                and min(key) >= 1
                and all(abs(t - k) <= 0.2 for t, k in zip(dt, key))
            ):
                counts[key] += 1
    return counts


from math import isfinite, atan2, hypot
from reconstruct import velocity, displacement, interpolate
from features import CORE, CONTEXT

COLUMNS = CORE + CONTEXT + ["query_fraction"]


def supported(pattern):
    left, gap, right = pattern
    return left in (1, 2, 3) and gap in (2, 3) and right in (1, 2, 3)


def observed(four):
    """Intervals in seconds between P, A, B, N. A and B span the gap."""
    dt = [b[0] - a[0] for a, b in pairwise(four)]
    return (
        tuple(round(t) for t in dt)
        if all(abs(t - round(t)) <= 0.2 for t in dt)
        else None
    )


def inputs(four, j):
    """Build prediction inputs from retained observations only."""
    p, a, b, n = four
    pattern = observed(four)
    if not pattern or not supported(pattern) or not usable(four):
        raise ValueError("Unsupported sampling or low quality inputs")
    if j not in range(1, pattern[1]):
        raise ValueError("Query must be an interior step")
    T = b[0] - a[0]
    rot = velocity(a).conjugate() / abs(velocity(a))
    d = displacement(a, b) * rot
    u = abs(velocity(a))
    v = velocity(b) * rot
    before, after = velocity(p) * rot, velocity(n) * rot
    f = j / pattern[1]
    pos, _ = interpolate(d, u, v, T, f * T)
    vel = u + (v - u) * f
    x = [
        T,
        d.real,
        d.imag,
        u,
        v.real,
        v.imag,
        a[0] - p[0],
        before.real,
        before.imag,
        n[0] - b[0],
        after.real,
        after.imag,
        f,
    ]
    return x, [pos.real, pos.imag, vel.real, vel.imag], rot


def terrain_features(four, x):
    dz = four[2][3] - four[1][3]
    return [dz, atan2(-dz, hypot(x[1], x[2]))]


def examples(points, pattern, *, terrain=False, include_rotation=False):
    """Hide all interior fixes between each pair of retained observations."""
    left, gap, right = pattern
    width = left + gap + right
    for start in range(len(points) - width):
        w = points[start : start + width + 1]
        if not all(0.8 <= b[0] - a[0] <= 1.2 for a, b in pairwise(w)) or not usable(w):
            continue
        a = w[left]
        four = (w[0], a, w[left + gap], w[-1])
        if observed(four) != pattern:
            continue
        for j in range(1, gap):
            x, baseline, rot = inputs(four, j)
            if terrain:
                x += terrain_features(four, x)
            target = w[left + j]
            pos = displacement(a, target) * rot
            vel = velocity(target) * rot
            y = [pos.real, pos.imag, vel.real, vel.imag]
            if all(map(isfinite, x + y)):
                row = x, baseline, [v - b for v, b in zip(y, baseline)]
                yield (*row, rot) if include_rotation else row


if __name__ == "__main__":
    counts = patterns(tracks("train"))
    print(sum(counts.values()), sum(n for k, n in counts.items() if supported(k)))


def load_reconstructor(path=ROOT / "mixed/mixed.pt"):
    """Return an offline predictor accepting four observed GPS rows P,A,B,N."""
    import torch
    from midpoint import mlp

    ck = torch.load(path, weights_only=True, map_location="cpu")
    columns = ck["columns"]
    if columns not in (COLUMNS, COLUMNS + ["dz"], COLUMNS + ["dz", "descent_angle"]):
        raise ValueError("Unexpected checkpoint schema")
    model = mlp(len(columns), ck.get("width", 64), ck.get("depth", 2))
    model.load_state_dict(ck["state"])
    model.eval()

    @torch.inference_mode()
    def predict(four):
        pattern = observed(four)
        if pattern not in ck["patterns"]:
            raise ValueError("Pattern absent from training")
        guesses = []
        for j in range(1, pattern[1]):
            x, b, rot = inputs(four, j)
            if len(columns) > len(x):
                x += terrain_features(four, x)[: len(columns) - len(x)]
            z = (torch.tensor(x, dtype=torch.float64) - ck["mu"]) / ck["sd"]
            out = (
                model(z.float()).double() * ck["spread"]
                + ck["center"]
                + torch.tensor(b, dtype=torch.float64)
            )
            dx, dy, u, v = out.tolist()
            pos = complex(dx, dy) / rot
            vel = complex(u, v) / rot
            guesses.append(
                dict(
                    observed=False,
                    time=four[1][0] + x[0] * x[-1],
                    east_m=pos.real,
                    north_m=pos.imag,
                    east_mps=vel.real,
                    north_mps=vel.imag,
                )
            )
        return guesses

    return predict
