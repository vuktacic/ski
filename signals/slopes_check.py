"""Run python -m signals.slopes_check at the project root."""

from itertools import islice
from statistics import mean, median
from sensor_audit import recordings

_, s = next(islice(recordings(), 2, None))
a = s["TotalAcceleration"]
t = [p["seconds_elapsed"] for p in a]
start = next(
    p["seconds_elapsed"] for p in s["LocationGps"] if round(p["seconds_elapsed"]) == 72
)
z = [r["z"] for r in a]
sm = [mean(z[max(0, i - 31) : i + 32]) for i in range(len(z))]
for signal, n in [(z, 1), (sm, 1), (sm, 32)]:
    slopes = [
        abs((signal[i + n] - signal[i]) / (t[i + n] - t[i]))
        for i in range(len(t) - n)
        if start <= (t[i + n] + t[i]) / 2 < start + 20
    ]
    print(n, median(slopes), max(slopes))
