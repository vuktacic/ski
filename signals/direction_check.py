"""python -m signals.direction_check. Post-hoc diagnostic on timing matches."""

from baseline import detect, stretches, reversals, match, recordings
from collections import Counter

counts = Counter()
for _, s in recordings():
    rates = dict(detect(s["TotalAcceleration"]))
    for g in stretches(s["LocationGps"]):
        lo, hi = [g[i]["seconds_elapsed"] for i in (1, -2)]
        pred = [t for t in rates if lo <= t <= hi]
        after = {
            a["seconds_elapsed"]: (b["bearing"] - a["bearing"] + 180) % 360 - 180
            for a, b in zip(g, g[1:])
        }
        for t, r in match(pred, reversals(g)):
            # Higher Z during left arcs predicts a positive slope entering a left arc.
            counts["left" if after[r] < 0 else "right", rates[t] * after[r] < 0] += 1
print(counts)
