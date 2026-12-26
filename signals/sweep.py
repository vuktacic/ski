"""Run python -m signals.sweep from the project root."""

from local_paths import SIGNALS
from baseline import detect, stretches, reversals, match, shifted_hits, recordings
from random import Random
from pathlib import Path
import json

grid = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3]
runs = []
for _, s in recordings():
    segments = [
        (g[1]["seconds_elapsed"], g[-2]["seconds_elapsed"], reversals(g))
        for g in stretches(s["LocationGps"])
    ]
    # Strongest-first suppression means weaker peaks never suppress stronger ones.
    peaks = {d: detect(s["TotalAcceleration"], 0.5, d) for d in grid}
    assert detect(s["TotalAcceleration"], 2, 1) == [
        (t, v) for t, v in peaks[1] if abs(v) >= 2
    ]
    runs.append((segments, peaks))


def evaluate(threshold, spacing, trials=200):
    rng = Random(42)
    hits = refs = count = shifted = 0
    for segments, peaks in runs:
        times = [t for t, v in peaks[spacing] if abs(v) >= threshold]
        for lo, hi, ref in segments:
            pred = [t for t in times if lo <= t <= hi]
            hits += len(match(pred, ref))
            refs += len(ref)
            count += len(pred)
            shifted += sum(
                shifted_hits(pred, ref, lo, hi - lo, rng) for _ in range(trials)
            )
    return [
        threshold,
        spacing,
        count,
        hits,
        refs,
        round(shifted / trials, 2) if trials else None,
    ]


rows = [evaluate(t, 1) for t in grid] + [evaluate(1, d) for d in grid]
assert rows[2][2:5] == [607, 258, 311]
for t, d, n, h, r, s in rows:
    print(
        t,
        d,
        n,
        h,
        round(h / n * 100, 1),
        round(h / r * 100, 1),
        round(200 * h / (n + r), 1),
        s,
    )
SIGNALS.mkdir(parents=True, exist_ok=True)
(SIGNALS / "sweep.json").write_text(json.dumps(rows))
folder = SIGNALS
(folder / "sweep.html").write_text(
    (Path(__file__).with_name("sweep.in"))
    .read_text()
    .replace("__ROWS__", json.dumps(rows))
)

# All combinations, without repeating the random-shift control.
joint = [evaluate(t, d, 0)[:5] for t in grid for d in grid]
joint.sort(key=lambda x: 2 * x[3] / (x[2] + x[4]), reverse=True)
(folder / "joint.json").write_text(json.dumps(joint))
for t, d, n, h, r in joint[:5]:
    print(
        t,
        d,
        n,
        h,
        round(h / n * 100, 1),
        round(h / r * 100, 1),
        round(200 * h / (n + r), 2),
    )
print(evaluate(*joint[0][:2]))
