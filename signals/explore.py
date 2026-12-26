"""Generate a local sampling experiment from the second Android recording."""

from local_paths import SIGNALS
from itertools import islice
import json
from math import hypot
from pathlib import Path
from sensor_audit import recordings


def main():
    _, streams = next(islice(recordings(), 1, None))
    gps = [r for r in streams["LocationGps"] if 72 <= round(r["seconds_elapsed"]) <= 92]
    start = gps[0]["seconds_elapsed"]
    # Express bearings near north as signed angles so 359 -> 1 is a 2 degree change.
    course = [
        [
            round(r["seconds_elapsed"] - start, 3),
            round((r["bearing"] + 180) % 360 - 180, 2),
        ]
        for r in gps
    ]
    acc = [
        [
            round(r["seconds_elapsed"] - start, 4),
            round(hypot(r["x"], r["y"], r["z"]), 2),
        ]
        for r in streams["TotalAcceleration"]
        if start <= r["seconds_elapsed"] <= gps[-1]["seconds_elapsed"]
    ]
    template = Path(__file__).with_suffix(".in").read_text()
    SIGNALS.mkdir(parents=True, exist_ok=True)
    (SIGNALS / "experiment.html").write_text(
        template.replace("DATA", json.dumps([course, acc]))
    )


if __name__ == "__main__":
    main()
