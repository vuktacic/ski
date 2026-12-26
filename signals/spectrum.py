"""python -m signals.spectrum · direct Fourier projections on the lab clip."""

from local_paths import ANNOTATIONS, SIGNALS
from itertools import islice
from math import pi, cos, sin, hypot
from statistics import mean
from pathlib import Path
import json
from sensor_audit import recordings

_, s = next(islice(recordings(), 1, None))
start, end = [
    next(
        p["seconds_elapsed"]
        for p in s["LocationGps"]
        if round(p["seconds_elapsed"]) == t
    )
    for t in (72, 92)
]
rows = [p for p in s["TotalAcceleration"] if start <= p["seconds_elapsed"] < end]
n = len(rows)
dt = (rows[-1]["seconds_elapsed"] - rows[0]["seconds_elapsed"]) / (n - 1)
z0 = mean(p["z"] for p in rows)
z = [p["z"] - z0 for p in rows]
waves = []
for k in range(1, 21):
    a = sum(x * cos(2 * pi * k * i / n) for i, x in enumerate(z)) * 2 / n
    b = sum(x * sin(2 * pi * k * i / n) for i, x in enumerate(z)) * 2 / n
    waves.append([a, b, hypot(a, b)])
    print(
        k,
        round(k / (n * dt), 3),
        round(hypot(a, b), 3),
        round(100 * n * (a * a + b * b) / (2 * sum(x * x for x in z)), 3),
    )
print(n, dt, z0)
template = Path(__file__).with_name("fourier.in")
if template.exists():
    marks = json.loads((ANNOTATIONS / "run2-transitions.json").read_text())[
        "rounded_seconds"
    ]
    SIGNALS.mkdir(parents=True, exist_ok=True)
    (SIGNALS / "fourier.html").write_text(
        template.read_text()
        .replace("__MARKS__", json.dumps([t - 72 for t in marks]))
        .replace("__DATA__", json.dumps([z, waves]))
    )
