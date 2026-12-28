"""Compare the skier with themself on measured, repeated sections only."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from local_paths import ARTIFACTS

OUT = ARTIFACTS / "repeatability"
NAMES = ["speed", "turn_rate", "speed_change"]


def describe(w):
    t = w[-1]["time_s"] - w[0]["time_s"]
    bearings = np.array([p["bearing_deg"] for p in w])
    changes = (np.diff(bearings) + 180) % 360 - 180
    speeds = [p["speed_mps"] for p in w]
    return [np.mean(speeds), np.abs(changes).sum() / t, speeds[-1] - speeds[0]]


def collect(db):
    resorts = defaultdict(list)
    for r in db.execute("select * from runs where source='slopes' order by day,run_id"):
        for w in quality_windows(db, r["run_id"], 5):
            if abs(w[-1]["time_s"] - w[0]["time_s"] - 4) > 0.1:
                continue
            resorts[r["resort"]].append(
                (
                    r["day"],
                    r["run_id"],
                    w[0]["time_s"],
                    w[2]["seq"],
                    [(p["lon"], p["lat"]) for p in w],
                    describe(w),
                )
            )
    return resorts


def match(rows, radius=15, angle=45):
    day, run, time, seq, ll, metrics = map(np.array, zip(*rows))
    lon, lat = ll.reshape(-1, 2).T
    project = Transformer.from_crs(
        4326, 32600 + int((lon.mean() + 180) // 6) + 1, always_xy=True
    )
    xy = np.column_stack(project.transform(lon, lat)).reshape(-1, 5, 2)
    delta = xy[:, -1] - xy[:, 0]
    direction = np.arctan2(delta[:, 1], delta[:, 0])
    tree = cKDTree(xy[:, 2])
    pairs = tree.query_pairs(radius, output_type="ndarray")
    a, b = pairs.T
    ok = (run[a] != run[b]) & (
        np.cos(direction[a] - direction[b]) >= np.cos(np.radians(angle))
    )
    pairs = pairs[ok]
    dist = np.linalg.norm(xy[pairs[:, 0], 2] - xy[pairs[:, 1], 2], axis=1)
    # Nearest other pass in each group, selected without comparing speeds or turn rates.
    nearest = np.full((len(rows), 2), -1)
    for i, j in pairs[np.argsort(dist)]:
        k = int(day[i] != day[j])
        if nearest[i, k] < 0:
            nearest[i, k] = j
        if nearest[j, k] < 0:
            nearest[j, k] = i
    pools = {d: np.flatnonzero(day == d) for d in np.unique(day)}
    rng = np.random.default_rng(2028)
    last = {}
    selected = []
    for i, (j, k) in enumerate(nearest):
        if min(j, k) < 0 or time[i] - last.get(run[i], -np.inf) < 3.9:
            continue
        last[run[i]] = time[i]
        # Unmatched comparison uses the same other date, at least 150 m away.
        pool = pools[day[k]]
        far = pool[
            (np.linalg.norm(xy[pool, 2] - xy[i, 2], axis=1) > 150)
            & (np.cos(direction[pool] - direction[i]) >= np.cos(np.radians(angle)))
        ]
        if not len(far):
            continue
        selected.append((i, j, k, rng.choice(far)))
    ids = np.array(selected, dtype=int).reshape(-1, 4)
    return ids, metrics, day, run, seq, xy


def write(file, rows):
    with (OUT / file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with connect(FROZEN) as db:
        resorts = collect(db)
    details = []
    summary = []
    for radius, angle in [(15, 45), (10, 30), (20, 60)]:
        groups = []
        for resort, rows in resorts.items():
            ids, m, day, run, seq, xy = match(rows, radius, angle)
            if not len(ids):
                continue
            if radius == 15:
                for ix in ids:
                    row = {"resort": resort}
                    for name, i in zip(["anchor", "same", "other", "far"], ix):
                        row[name + "_day"] = day[i]
                        row[name + "_run"] = run[i]
                        row[name + "_seq"] = seq[i]
                        row[name + "_distance"] = np.linalg.norm(
                            xy[i, 2] - xy[ix[0], 2]
                        )
                        for label, val in zip(NAMES, m[i]):
                            row[name + "_" + label] = val
                    details.append(row)
            groups.append((resort, m[ids], day[ids], run[ids]))
        groups.append(("All", *(np.concatenate(v) for v in list(zip(*groups))[1:])))
        for resort, x, days, runs in groups:
            diff = abs(x[:, 1:] - x[:, :1])
            print(
                radius,
                resort,
                len(x),
                len(np.unique(days[:, :3])),
                len(np.unique(runs[:, :3])),
                np.median(x[:, 0], axis=0).round(2),
                np.median(diff, axis=0).round(2).tolist(),
            )
            for j, metric in enumerate(NAMES):
                for k, mode in enumerate(["same", "other", "far"]):
                    vals = diff[:, k, j]
                    summary.append(
                        {
                            "radius": radius,
                            "angle": angle,
                            "resort": resort,
                            "n": len(x),
                            "metric": metric,
                            "mode": mode,
                            "median_gap": np.median(vals),
                            "q25": np.percentile(vals, 25),
                            "q75": np.percentile(vals, 75),
                            "anchor_median": np.median(x[:, 0, j]),
                        }
                    )
    write("sections.csv", details)
    write("summary.csv", summary)
    (OUT / "review.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__DATA__", json.dumps(summary, allow_nan=False))
    )


if __name__ == "__main__":
    main()
