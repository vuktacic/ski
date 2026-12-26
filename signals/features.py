"""python -m signals.features · descriptive checks on the labelled clip."""

from local_paths import ANNOTATIONS
from itertools import islice
import json
from statistics import mean
from sensor_audit import recordings

_, streams = next(islice(recordings(), 1, None))
marks = json.loads((ANNOTATIONS / "run2-transitions.json").read_text())[
    "rounded_seconds"
]
gps = {round(r["seconds_elapsed"]): r for r in streams["LocationGps"]}
results = []
for a, b in zip(marks, marks[1:]):
    fixes = [gps[i] for i in range(a, b + 1)]
    changes = [
        (q["bearing"] - p["bearing"] + 180) % 360 - 180
        for p, q in zip(fixes, fixes[1:])
    ]
    t0, t1 = (gps[i]["seconds_elapsed"] for i in (a, b))
    rows = [r for r in streams["TotalAcceleration"] if t0 <= r["seconds_elapsed"] < t1]
    axes = [round(mean(r[k] for r in rows), 2) for k in "xyz"]
    results.append(
        [
            a,
            b,
            "R" if sum(changes) > 0 else "L",
            round(t1 - t0, 2),
            [round(x, 1) for x in changes],
            axes,
        ]
    )
print(json.dumps(results))
