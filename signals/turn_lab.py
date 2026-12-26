"""Build the local turn experiment without storing absolute coordinates."""

from local_paths import SIGNALS
import json
from itertools import islice
from math import cos, sin, radians, hypot
from pathlib import Path
from statistics import median

from sensor_audit import recordings, intervals


def sample():
    _, streams = next(islice(recordings(), 1, None))
    fixes = [
        r for r in streams["LocationGps"] if 72 <= round(r["seconds_elapsed"]) <= 92
    ]
    assert len(fixes) == 21 and all(0.8 < dt < 1.2 for dt in intervals(fixes))
    origin = fixes[0]
    gps = []
    for r in fixes:
        angle = radians(r["bearing"])
        gps.append(
            dict(
                t=r["seconds_elapsed"],
                x=6371000
                * radians(r["longitude"] - origin["longitude"])
                * cos(radians(origin["latitude"])),
                y=6371000 * radians(r["latitude"] - origin["latitude"]),
                u=r["speed"] * sin(angle),
                v=r["speed"] * cos(angle),
                accuracy=r["bearingAccuracy"],
            )
        )
    acc = [
        (r["seconds_elapsed"], hypot(r["x"], r["y"], r["z"]))
        for r in streams["TotalAcceleration"]
    ]
    print(
        "Run 2, 200–230 s median magnitude", median(a for t, a in acc if 200 <= t < 230)
    )
    return gps, [(t, a) for t, a in acc if gps[0]["t"] <= t <= gps[-1]["t"]]


if __name__ == "__main__":
    page = (
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__SAMPLE__", json.dumps(sample()))
    )
    SIGNALS.mkdir(parents=True, exist_ok=True)
    (SIGNALS / "turn-lab.html").write_text(page)
