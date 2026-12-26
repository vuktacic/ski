"""Run python -m signals.compare_algorithms at project root."""

from itertools import accumulate, groupby, pairwise
from statistics import mean, median
from random import Random
from baseline import detect, match, recordings, reversals, stretches


def levels(acc):
    sums = list(accumulate((p["z"] for p in acc), initial=0))

    def avg(i, half):
        return (sums[i + half + 1] - sums[i - half]) / (2 * half + 1)

    states = [
        (acc[i]["seconds_elapsed"], avg(i, 31) > avg(i, 156))
        for i in range(156, len(acc) - 156)
    ]
    prev = None
    for left, group in groupby(states, key=lambda p: p[1]):
        rows = list(group)
        if rows[-1][0] - rows[0][0] >= 0.25:
            if prev is not None and left != prev:
                yield rows[0][0], left
            prev = left


def score(events, ref):
    pairs = match(sorted(events), sorted(ref))
    return (
        len(pairs),
        sum(events[p] == ref[r] for p, r in pairs),
        [abs(p - r) for p, r in pairs],
    )


def compare(runs, name):
    rng = Random(42)
    shifts = [[0, 0] for _ in range(200)]
    errors = []
    total = refs = correct = 0
    for run, (segments, methods) in enumerate(runs, 1):
        n = r = h = c = 0
        for g in segments:
            lo, hi = g[1]["seconds_elapsed"], g[-2]["seconds_elapsed"]
            events = {t: left for t, left in methods[name] if lo <= t <= hi}
            after = {
                a["seconds_elapsed"]: (b["bearing"] - a["bearing"] + 180) % 360 - 180
                < 0
                for a, b in pairwise(g)
            }
            ref = {t: after[t] for t in reversals(g)}
            hits, ok, err = score(events, ref)
            errors.extend(err)
            n += len(events)
            r += len(ref)
            h += hits
            c += ok
            for counts in shifts:
                delta = rng.random() * (hi - lo)
                moved = {
                    lo + (t - lo + delta) % (hi - lo): left
                    for t, left in events.items()
                }
                assert len(moved) == len(events)
                a, b, _ = score(moved, ref)
                counts[0] += a
                counts[1] += b
        total += n
        refs += r
        correct += c
        print(
            name,
            run,
            n,
            r,
            h,
            c,
            round(200 * h / (n + r), 1),
            round(200 * c / (n + r), 1),
        )
    print(name, total, refs, len(errors), correct, median(errors))
    for k, v in enumerate([len(errors), correct]):
        control = [s[k] for s in shifts]
        print(
            "P R F1",
            v / total,
            v / refs,
            2 * v / (total + refs),
            "shift",
            mean(control),
            min(control),
            max(control),
            2 * mean(control) / (total + refs),
        )
    if name == "peaks":
        assert (total, refs, len(errors), correct) == (607, 311, 258, 221)


if __name__ == "__main__":
    runs = []
    for _, s in recordings():
        acc = s["TotalAcceleration"]
        runs.append(
            (
                list(stretches(s["LocationGps"])),
                {
                    "peaks": [(t, v > 0) for t, v in detect(acc)],
                    "levels": list(levels(acc)),
                },
            )
        )
    for name in ("peaks", "levels"):
        compare(runs, name)
