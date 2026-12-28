"""Descriptive skiing profiles using measured Slopes GPS only."""

import json
from collections import defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from dataset.loader import connect, moving
from dataset.quality import FROZEN

from .archive import candidates
from .repeatability import OUT, collect, write


def winter(day):
    return int(day[:4]) + int(day[5:7] >= "07")


def quartiles(x):
    return np.percentile(x, [25, 50, 75]).round(3).tolist() if len(x) else None


def arcs(db):
    all_arcs = []
    rates = []
    for run in db.execute(
        "select * from runs where source='slopes' order by day,run_id"
    ):
        rows = [
            dict(r)
            for r in db.execute(
                "select * from assessed where run_id=? order by seq", (run["run_id"],)
            )
        ]
        if not rows:
            continue
        for a in candidates(rows, False):
            if not a["bounded"] or a["last"] - a["first"] < 2:
                continue
            all_arcs.append(
                {
                    "run": run["run_id"],
                    "day": run["day"],
                    "resort": run["resort"],
                    "season": winter(run["day"]),
                    "first": a["first"],
                    "last": a["last"],
                    "side": a["side"],
                    "swing": abs(a["swing_deg"]),
                    "duration": a["duration_s"],
                    "radius": a["radius_m"],
                    "speed": a["length_m"] / a["duration_s"],
                    "loss": a["loss_mps"],
                }
            )
        block = []
        for a, b in pairwise(rows):
            if all(p["observed"] and p["eligible"] for p in (a, b)) and moving(a, b):
                block.append(
                    ((a["bearing_deg"] - b["bearing_deg"] + 180) % 360 - 180)
                    / (b["time_s"] - a["time_s"])
                )
            elif block:
                rates.append(np.array(block))
                block = []
        if block:
            rates.append(np.array(block))
    return all_arcs, rates


def adjacent(rows):
    pairs = []
    for a, b in pairwise(rows):
        if a["run"] == b["run"] and a["last"] == b["first"] and a["side"] != b["side"]:
            pairs.append((a, b) if a["side"] == "L" else (b, a))
    return pairs


def profile(rows):
    pairs = adjacent(rows)
    keys = ["radius", "duration", "speed", "loss", "swing"]

    def stats(sub):
        return {"n": len(sub), **{k: quartiles([r[k] for r in sub]) for k in keys}}

    return {
        "all": stats(rows),
        "left": stats([r for r in rows if r["side"] == "L"]),
        "right": stats([r for r in rows if r["side"] == "R"]),
        "days": len({r["day"] for r in rows}),
        "runs": len({r["run"] for r in rows}),
        "pairs": len(pairs),
        "cycle": quartiles([a["duration"] + b["duration"] for a, b in pairs]),
        "gap": {k: quartiles([a[k] - b[k] for a, b in pairs]) for k in keys},
        "tighter": sum(a["radius"] < b["radius"] for a, b in pairs),
    }


def matches(rows, radius, angle):
    rows = sorted(rows, key=lambda r: r[0])
    day, run, time, seq, ll, m = map(np.array, zip(*rows))
    season = np.array([winter(d) for d in day])
    lon, lat = ll.reshape(-1, 2).T
    project = Transformer.from_crs(
        4326, 32600 + int((lon.mean() + 180) // 6) + 1, always_xy=True
    )
    xy = np.column_stack(project.transform(lon, lat)).reshape(-1, 5, 2)
    delta = xy[:, -1] - xy[:, 0]
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    a, b = cKDTree(xy[:, 2]).query_pairs(radius, output_type="ndarray").T
    ok = (season[a] != season[b]) & (
        np.cos(heading[a] - heading[b]) >= np.cos(np.radians(angle))
    )
    a, b = a[ok], b[ok]
    dist = np.linalg.norm(xy[a, 2] - xy[b, 2], axis=1)
    for earlier, later in combinations(np.unique(season), 2):
        used = defaultdict(list)
        for z in np.argsort(dist):
            i, j = a[z], b[z]
            if season[i] != earlier or season[j] != later:
                continue
            if any(abs(t - time[k]) < 3.9 for k in (i, j) for t in used[run[k]]):
                continue
            for k in (i, j):
                used[run[k]].append(time[k])
            yield {
                "early": int(earlier),
                "late": int(later),
                "day_a": day[i],
                "day_b": day[j],
                "run_a": run[i],
                "run_b": run[j],
                "seq_a": seq[i],
                "seq_b": seq[j],
                "distance": dist[z],
                "speed_a": m[i, 0] * 3.6,
                "speed_b": m[j, 0] * 3.6,
                "turn_a": m[i, 1],
                "turn_b": m[j, 1],
            }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with connect(FROZEN) as db:
        sections = collect(db)
        turns, rates = arcs(db)
    write("measured_arcs.csv", turns)
    profiles = {}
    for limit in [10, 20, 30]:
        data = [a for a in turns if a["swing"] >= limit]
        p = profiles[limit] = {}
        for group in ["All", *sections, 2024, 2025, 2026]:
            sub = [a for a in data if group in ("All", a["resort"], a["season"])]
            p[group] = profile(sub)
        print(limit, p["All"])
    lag = []
    for seconds in range(1, 13):
        usable = [x for x in rates if len(x) > seconds]
        a, b = [
            np.concatenate(s)
            for s in zip(*[(x[:-seconds], x[seconds:]) for x in usable])
        ]
        lag.append([seconds, len(a), round(float(np.corrcoef(a, b)[0, 1]), 3)])
    print("lag", lag)
    result = []
    for radius, angle in [(10, 30), (15, 45), (20, 60)]:
        for resort, rows in sections.items():
            for r in matches(rows, radius, angle):
                result.append(dict(resort=resort, radius=radius, angle=angle, **r))
    write("season_pairs.csv", result)
    summaries = []
    for key in sorted(
        {(r["radius"], r["resort"], r["early"], r["late"]) for r in result}
    ):
        radius, resort, early, late = key
        rows = [
            r
            for r in result
            if (r["radius"], r["resort"], r["early"], r["late"]) == key
        ]
        row = {
            "radius": radius,
            "resort": resort,
            "early": early,
            "late": late,
            "n": len(rows),
            "days_a": len({r["day_a"] for r in rows}),
            "days_b": len({r["day_b"] for r in rows}),
        }
        for k in ["speed", "turn"]:
            a, b = [np.array([r[k + "_" + s] for r in rows]) for s in "ab"]
            row[k] = [float(np.median(a)), float(np.median(b)), quartiles(b - a)]
        print(row)
        summaries.append(row)
    report = {"profiles": profiles, "lag": lag, "seasons": summaries}
    (OUT / "style.json").write_text(json.dumps(report, allow_nan=False))
    (OUT / "style.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__DATA__", json.dumps(report, allow_nan=False))
    )


if __name__ == "__main__":
    main()
