"""python -m signals.smoothing from the repo root."""

from local_paths import ANNOTATIONS, SIGNALS
from bisect import bisect_left
from itertools import islice
import json
from pathlib import Path
from statistics import mean, pstdev
from sensor_audit import recordings

root = SIGNALS
root.mkdir(parents=True, exist_ok=True)
import sys

run = 3 if "--fresh" in sys.argv else 2
_, streams = next(islice(recordings(), run - 1, None))
gps = {
    round(p["seconds_elapsed"]): p["seconds_elapsed"] for p in streams["LocationGps"]
}
marks = json.loads((ANNOTATIONS / "run2-transitions.json").read_text())["rounded_seconds"]
if run == 3:
    bearings = {
        round(p["seconds_elapsed"]): p["bearing"] for p in streams["LocationGps"]
    }
    delta = {
        i: (bearings[i + 1] - bearings[i] + 180) % 360 - 180 for i in range(72, 92)
    }
    marks = [i for i in range(73, 92) if delta[i - 1] * delta[i] < 0]
start, end = gps[72], gps[92]
acc = streams["TotalAcceleration"]
times = [p["seconds_elapsed"] for p in acc]
z = [p["z"] for p in acc]
assert times[0] < start - 2 and times[-1] > end + 2
assert all(0.015 < b - a < 0.017 for a, b in zip(times, times[1:]))


def window(t, w):
    return z[bisect_left(times, t - w / 2) : bisect_left(times, t + w / 2)]


clip = times[bisect_left(times, start) : bisect_left(times, end)]
center = mean(window((start + end) / 2, end - start))
series = []
for w in [0.1, 1, 4]:
    values = [mean(window(t, w)) - center for t in clip]
    sizes = [len(window(t, w)) for t in clip]
    print(w, min(sizes), max(sizes), min(values), max(values), pstdev(values))
    series.append([round(v, 4) for v in values])
data = dict(
    t=[round(t - start, 5) for t in clip],
    z=series,
    gps=[round(gps[i] - start, 4) for i in marks],
)
template = Path(__file__).with_name("smoothing.in")
if template.exists():
    html = template.read_text().replace("__DATA__", json.dumps(data))
    if run == 3:
        html = html.replace("Run 2", "Run 3").replace(
            "run2-smoothing-v1", "run3-smoothing-v1"
        )
        html = html.replace("GPS marks", "GPS reversals").replace(
            "of 7 GPS", f"of {len(marks)} GPS"
        )
    (root / ("fresh.html" if run == 3 else "smoothing.html")).write_text(html)
