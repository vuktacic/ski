"""Read a Slopes export in place. Times are seconds, distances are metres."""

from bisect import bisect_left
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from statistics import median
from xml.etree import ElementTree
from zipfile import ZipFile
import sys


def epoch(value):
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S %z").timestamp()


def sessions(path):
    with ZipFile(path) as export:
        for name in sorted(export.namelist()):
            if not name.endswith(".slopes"):
                continue
            with ZipFile(BytesIO(export.read(name))) as activity:
                meta = ElementTree.fromstring(activity.read("Metadata.xml"))
                tracks = {}
                for source in ("GPS", "RawGPS"):
                    rows = activity.read(source + ".csv").splitlines()
                    tracks[source] = [
                        tuple(map(float, row.split(b","))) for row in rows
                    ]
                yield meta, tracks


def runs(meta, rows):
    times = [row[0] for row in rows]
    if times != sorted(times):
        raise ValueError("Non-monotonic timestamps")
    for action in meta.iter("Action"):
        if action.get("type") == "Run":
            start, end = (epoch(action.get(k)) for k in ("start", "end"))
            yield action, rows[bisect_left(times, start) : bisect_left(times, end)]


def audit(path):
    dates, ids, elapsed, duration = set(), set(), 0, 0
    counts = Counter()
    intervals = {"GPS": [], "RawGPS": []}
    stretches = []
    slow_gap = 0
    for meta, tracks in sessions(path):
        dates.add(meta.get("start")[:10])
        ids.add(meta.get("identifier"))
        elapsed += epoch(meta.get("end")) - epoch(meta.get("start"))
        counts["sessions"] += 1
        for action, points in runs(meta, tracks["GPS"]):
            counts["runs"] += 1
            span = 0
            for a, b in zip(points, points[1:]):
                dt = b[0] - a[0]
                # Column 6 appears to be speed in m/s. These are exploratory cuts.
                if dt >= 5 and 0 <= min(a[5], b[5]) and max(a[5], b[5]) < 2:
                    slow_gap += dt
                if 0.8 <= dt <= 1.2 and min(a[5], b[5]) >= 5:
                    span += dt
                else:
                    stretches.append(span)
                    span = 0
            stretches.append(span)
            duration += float(action.get("duration"))
        for key, rows in tracks.items():
            counts[key] += len(rows)
            for _, points in runs(meta, rows):
                counts[key + " in runs"] += len(points)
                intervals[key].extend(b[0] - a[0] for a, b in zip(points, points[1:]))
    dense = [x for x in stretches if x >= 12]
    print(f"{len(dense)} dense stretches, {sum(dense) / 3600:.2f} h")
    print(f"Long gaps with slow endpoints: {slow_gap / 3600:.2f} h")
    print(dict(counts), len(ids), "unique IDs,", len(dates), "dates")
    print(
        f"Session spans {elapsed / 3600:.2f} h, Run durations {duration / 3600:.2f} h"
    )
    for key, dt in intervals.items():
        print(key, "median seconds", round(median(dt), 2))
        for lo, hi in [(0, 1.5), (1.5, 2.5), (2.5, 5), (5, float("inf"))]:
            group = [x for x in dt if lo <= x < hi]
            print(
                f"  [{lo}, {hi}) s   {len(group) / len(dt):6.1%} of steps   {sum(group) / 3600:.2f} h"
            )


if __name__ == "__main__":
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else next(Path("data").glob("*.zip")))
