"""Offline phone-Z transition baseline. Run with python baseline.py."""

from itertools import accumulate, pairwise
from random import Random
from statistics import mean, median

from sensor_audit import recordings


def detect(acc, threshold=1.0, separation=1.0):
    """Return peak times and signed slopes in m/s³ for continuous 62.5 Hz data."""
    t = [p["seconds_elapsed"] for p in acc]
    if any(not 0.015 < b - a < 0.017 for a, b in pairwise(t)):
        raise ValueError("Expected contiguous 62.5 Hz phone samples")
    sums = list(accumulate((p["z"] for p in acc), initial=0))
    smooth = [(b - a) / 63 for a, b in zip(sums, sums[63:])]
    slopes = [
        (t[i + 47], (smooth[i + 32] - smooth[i]) / (t[i + 63] - t[i + 31]))
        for i in range(len(smooth) - 32)
    ]
    peaks = [
        (time, rate)
        for (_, a), (time, rate), (_, b) in zip(slopes, slopes[1:], slopes[2:])
        if abs(rate) >= threshold and abs(a) < abs(rate) >= abs(b)
    ]
    # Strongest first. Check nearby time buckets for conflicts.
    kept = {}
    for time, rate in sorted(peaks, key=lambda p: -abs(p[1])):
        k = int(time // separation)
        if all(
            j not in kept or abs(time - kept[j][0]) >= separation
            for j in (k - 1, k, k + 1)
        ):
            kept[k] = time, rate
    return sorted(kept.values())


def stretches(gps):
    group = []
    for p in gps:
        if p["speed"] < 5 or (
            group
            and not 0.8 <= p["seconds_elapsed"] - group[-1]["seconds_elapsed"] <= 1.2
        ):
            if len(group) >= 7:
                yield group
            group = []
        if p["speed"] >= 5:
            group.append(p)
    if len(group) >= 7:
        yield group


def reversals(points):
    delta = [
        (b["bearing"] - a["bearing"] + 180) % 360 - 180 for a, b in pairwise(points)
    ]
    return [
        p["seconds_elapsed"]
        for p, a, b in zip(points[1:], delta, delta[1:])
        if a * b < 0
    ]


def match(pred, ref, tolerance=0.75):
    """Sorted times. Maximize pair count, breaking ties by minimum total error."""
    # Each state holds count, negative error and a linked list of matched pairs.
    prev = [(0, 0, None)] * (len(ref) + 1)
    for t in pred:
        row = [(0, 0, None)]
        for j, r in enumerate(ref):
            best = max(prev[j + 1], row[-1], key=lambda x: x[:2])
            if abs(t - r) <= tolerance:
                n, score, tail = prev[j]
                candidate = n + 1, score - abs(t - r), (t, r, tail)
                if candidate[:2] > best[:2]:
                    best = candidate
            row.append(best)
        prev = row
    pairs = []
    tail = prev[-1][2]
    while tail:
        t, r, tail = tail
        pairs.append((t, r))
    return pairs[::-1]


def shifted_hits(pred, ref, start, width, rng):
    shift = rng.random() * width
    times = sorted(start + (t - start + shift) % width for t in pred)
    # For count alone, pair the earliest compatible events.
    hits = j = 0
    for t in times:
        while j < len(ref) and ref[j] < t - 0.75:
            j += 1
        if j < len(ref) and ref[j] <= t + 0.75:
            hits += 1
            j += 1
    return hits


def evaluate():
    rng = Random(42)
    trials = [0] * 200
    errors = []
    predictions = references = 0
    seconds = 0
    for run, (_, streams) in enumerate(recordings(), 1):
        peaks = detect(streams["TotalAcceleration"])
        n = m = hits = 0
        for segment in stretches(streams["LocationGps"]):
            lo, hi = [segment[i]["seconds_elapsed"] for i in (1, -2)]
            pred = [t for t, _ in peaks if lo <= t <= hi]
            ref = reversals(segment)
            pairs = match(pred, ref)
            errors.extend(t - r for t, r in pairs)
            seconds += hi - lo
            n += len(pred)
            m += len(ref)
            hits += len(pairs)
            for i in range(len(trials)):
                trials[i] += shifted_hits(pred, ref, lo, hi - lo, rng)
        print(f"Run {run}: {hits} matches, {n} predictions, {m} references")
        predictions += n
        references += m
    print(
        f"{seconds:.1f}s, {len(errors)} matches, {predictions} predictions, {references} references"
    )
    if errors:
        print(
            f"Precision {len(errors) / predictions:.1%}, recall {len(errors) / references:.1%}"
        )
        print(
            f"Median absolute error {median(map(abs, errors)):.3f}s, signed {median(errors):.3f}s"
        )
    print(f"Shifted matches mean {mean(trials):.1f}, range {min(trials)}–{max(trials)}")


if __name__ == "__main__":
    evaluate()
