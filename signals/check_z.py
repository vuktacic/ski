"""Run python -m signals.check_z from repo root."""

from bisect import bisect_left
from itertools import groupby, pairwise
from statistics import mean, median
from sensor_audit import recordings


def arcs(gps):
    def steps():
        for a, b in pairwise(gps):
            t, u = a["seconds_elapsed"], b["seconds_elapsed"]
            change = (b["bearing"] - a["bearing"] + 180) % 360 - 180
            if not (0.8 <= u - t <= 1.2 and min(a["speed"], b["speed"]) >= 5):
                change = 0
            yield (change > 0) - (change < 0), t, u, change

    for sign, group in groupby(steps(), key=lambda step: step[0]):
        items = list(group)
        if sign and len(items) >= 2 and abs(sum(x[3] for x in items)) >= 15:
            yield sign, items[0][1], items[-1][2]


def pairs(streams):
    acc = streams["TotalAcceleration"]
    times = [p["seconds_elapsed"] for p in acc]

    def z(a, b):
        return mean(p["z"] for p in acc[bisect_left(times, a) : bisect_left(times, b)])

    prev = None
    for sign, a, b in arcs(streams["LocationGps"]):
        if prev and prev[0] == -sign and prev[2] == a:
            yield sign, sign * (z(prev[1], a) - z(a, b))
            prev = None
        else:
            prev = sign, a, b


if __name__ == "__main__":
    for i, (_, streams) in enumerate(recordings(), 1):
        if i == 2:
            continue
        d = [delta for _, delta in pairs(streams)]
        print(
            i,
            len(d),
            sum(x > 0 for x in d),
            median(d) if d else None,
            mean(d) if d else None,
        )
