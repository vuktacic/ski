"""Inspect Android recordings in place. Run numbers follow recording time."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def recordings():
    for path in sorted(Path("data").glob("*.zip")):
        with ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".json")]
            for name in sorted(names, key=lambda n: n[-24:]):
                streams = defaultdict(list)
                for row in json.loads(archive.read(name)):
                    sensor = row.pop("sensor")
                    if sensor in ("Metadata", "Annotation"):
                        continue
                    streams[sensor].append(
                        {k: float(v) for k, v in row.items() if v and k != "time"}
                    )
                yield name, streams


def intervals(rows):
    return [b["seconds_elapsed"] - a["seconds_elapsed"] for a, b in zip(rows, rows[1:])]


if __name__ == "__main__":
    for name, streams in recordings():
        print(name, {k: len(v) for k, v in streams.items()})
        for key in ("TotalAcceleration", "LocationGps"):
            rows = streams[key]
            dt = intervals(rows)
            print(
                key,
                "span, median dt, min dt, max dt (s)",
                *(round(x, 4) for x in (sum(dt), median(dt), min(dt), max(dt))),
            )
        print("GPS speed (m/s), horizontal accuracy (m), bearing accuracy (deg)")
        rows = streams["LocationGps"]
        for key in ("speed", "horizontalAccuracy", "bearingAccuracy"):
            values = [r[key] for r in rows]
            print(key, *(round(f(values), 2) for f in (min, median, max)))
