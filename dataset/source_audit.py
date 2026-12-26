"""Read-only comparison of processed and raw Slopes fixes, within run boundaries."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median
from pathlib import Path
import json, csv
from reconstruct import archives, sessions, runs, displacement, velocity
from masking import observed, usable
from .loader import DATASET, connect

OUT = DATASET / "source-audit"


def align(p, r, tol=0.005):
    """Require a unique candidate in both directions. Never interpolate a match."""
    pt = [a[0] for a in p]
    rt = [a[0] for a in r]

    def candidates(t, ts):
        return range(bisect_left(ts, t - tol), bisect_right(ts, t + tol))

    for t in pt:
        x = candidates(t, rt)
        yield x[0] if len(x) == 1 and len(candidates(rt[x[0]], pt)) == 1 else None


def valid(p):
    return 5 <= p[5] <= 45 and 0 <= p[4] < 360


def mismatch(a, b):
    return abs(displacement(a, b) / (b[0] - a[0]) - (velocity(a) + velocity(b)) / 2)


def bin_dt(a, b):
    dt = b[0] - a[0]
    return round(dt) if 1 <= round(dt) <= 3 and abs(dt - round(dt)) <= 0.2 else 0


def summarize(pairs):
    if not pairs:
        return {}
    p, r = zip(*pairs)

    def stats(x):
        return dict(
            median=median(x),
            p95=sorted(x)[int(0.95 * (len(x) - 1))],
            over3=sum(v > 3 for v in x),
            over5=sum(v > 5 for v in x),
            over10=sum(v > 10 for v in x),
        )

    return dict(
        n=len(p),
        processed=stats(p),
        raw=stats(r),
        raw_better=sum(b < a - 1e-6 for a, b in pairs),
        processed_better=sum(a < b - 1e-6 for a, b in pairs),
        both_bad=sum(min(a, b) > 10 for a, b in pairs),
        raw_under3_when_processed_bad=sum(a > 10 and b < 3 for a, b in pairs),
    )


def csv_out(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def training_exposure(p, flags, keys):
    counts = Counter()
    for k in keys:
        l, g, _ = k
        for i in range(len(p) - sum(k)):
            block = p[i : i + sum(k) + 1]
            if not all(bin_dt(a, b) == 1 for a, b in pairwise(block)) or not usable(
                block
            ):
                continue
            keep = [i, i + l, i + l + g, i + sum(k)]
            if observed([p[j] for j in keep]) != k:
                continue
            counts["targets"] += g - 1
            for j in range(i + l + 1, i + l + g):
                if j in flags:
                    counts["flagged_target"] += 1
                if flags.intersection(keep):
                    counts["flagged_input"] += 1
                if j in flags or flags.intersection(keep):
                    counts["either"] += 1
    return counts


def splice(p, r, idx):
    """Counterfactual only. Replace both endpoints of severe processed steps."""
    take = set()
    for i, (a, b) in enumerate(pairwise(p)):
        j, h = idx[i : i + 2]
        if j is None or h != j + 1 or bin_dt(a, b) != 1 or bin_dt(r[j], r[h]) != 1:
            continue
        if (
            all(map(valid, (a, b, r[j], r[h])))
            and mismatch(a, b) > 10
            and mismatch(r[j], r[h]) < 3
        ):
            take.update((i, i + 1))
    checks = Counter()
    for i, (a, b) in enumerate(pairwise(p)):
        if (
            (i in take) == (i + 1 in take)
            or bin_dt(a, b) != 1
            or not valid(a)
            or not valid(b)
        ):
            continue
        u = r[idx[i]] if i in take else a
        v = r[idx[i + 1]] if i + 1 in take else b
        checks["boundaries"] += 1
        checks["new_severe"] += int(mismatch(u, v) > 10 >= mismatch(a, b))
        checks["severe_after"] += int(mismatch(u, v) > 10)
    return checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seams = Counter()
    case = []
    totals = Counter()
    groups = defaultdict(list)
    impact = defaultdict(Counter)
    perrun = []
    outliers = []
    position = []
    alt = []
    blocks = []
    with connect() as db:
        keys = json.loads(
            db.execute("select value from metadata where key='patterns'").fetchone()[0]
        )
        keys = [tuple(k) for k in keys]
        for f in archives():
            for m, t in sessions(f):
                session = m.get("identifier")
                for n, ((_, p), (_, r)) in enumerate(
                    zip(runs(m, t["GPS"]), runs(m, t["RawGPS"]), strict=True), 1
                ):
                    rid = f"slopes/{session}/{n}"
                    rec = db.execute(
                        "select * from runs where run_id=?", (rid,)
                    ).fetchone()
                    assert rec and rec["source_count"] == len(p)
                    split = rec["split"]
                    label = dict(
                        run_id=rid, day=rec["day"], resort=rec["resort"], split=split
                    )
                    idx = list(align(p, r))
                    seams.update(splice(p, r, idx))
                    if rec["day"] == "2024-03-24" and n == 10:
                        origin = next(a for a in p if a[0] - p[0][0] >= 269)
                        for i, j in enumerate(idx):
                            t0 = p[i][0] - p[0][0]
                            if j is None or not 268 < t0 < 371:
                                continue

                            def sample(a):
                                z = displacement(origin, a)
                                return [
                                    round(z.real, 2),
                                    round(z.imag, 2),
                                    round(a[4], 1),
                                    round(a[5], 2),
                                ]

                            case.append([round(t0, 2), sample(p[i]), sample(r[j])])
                    pairs = []
                    flags = set()
                    large = set()
                    pos_flags = set()
                    totals.update(dict(processed=len(p), raw=len(r)))
                    for i, j in enumerate(idx):
                        if j is None:
                            continue
                        a, u = p[i], r[j]
                        totals["matched"] += 1
                        totals["exact"] += a[0] == u[0]
                        d = abs(displacement(a, u))
                        position.append(d)
                        alt.append(abs(a[3] - u[3]))
                        if d > 10:
                            pos_flags.add(i)
                        totals["position_over10"] += d > 10
                        totals["position_same"] += d == 0
                        totals["speed_same"] += a[5] == u[5]
                        totals["bearing_same"] += a[4] == u[4]
                        totals["alt_change"] += abs(a[3] - u[3]) > 1
                        totals["heading_over90"] += (
                            valid(a)
                            and valid(u)
                            and abs((a[4] - u[4] + 180) % 360 - 180) > 90
                        )
                    for kind, stream in [("processed", p), ("raw", r)]:
                        totals[kind + "_over45"] += sum(x[5] > 45 for x in stream)
                        for a, b in pairwise(stream):
                            if bin_dt(a, b) == 1 and valid(a) and valid(b):
                                totals[kind + "_1s"] += 1
                                totals[kind + "_bad"] += mismatch(a, b) > 10
                    for i, (a, b) in enumerate(pairwise(p)):
                        k = bin_dt(a, b)
                        if not k or not valid(a) or not valid(b):
                            continue
                        e = mismatch(a, b)
                        if e > 10:
                            large.update([i, i + 1])
                            if k == 1:
                                flags.update([i, i + 1])
                        j, h = idx[i : i + 2]
                        if j is None or h is None or h != j + 1:
                            continue
                        u, v = r[j], r[h]
                        if not (valid(u) and valid(v) and bin_dt(u, v) == k):
                            continue
                        z = mismatch(u, v)
                        groups[f"{k}s"].append((e, z))
                        if k == 1:
                            pairs.append((e, z))
                            for key in (split, rec["resort"], rec["day"]):
                                groups[key].append((e, z))
                            if a[0] == u[0] and b[0] == v[0]:
                                groups["exact"].append((e, z))
                            if (
                                max(abs(displacement(a, u)), abs(displacement(b, v)))
                                < 1
                            ):
                                groups["positions_close"].append((e, z))
                        if max(e, z) > 10:
                            outliers.append(
                                dict(
                                    **label,
                                    elapsed_s=a[0] - p[0][0],
                                    step=k,
                                    processed=e,
                                    raw=z,
                                    offset_m=abs(displacement(a, u)),
                                    processed_speed=a[5],
                                    raw_speed=u[5],
                                    processed_bearing=a[4],
                                    raw_bearing=u[4],
                                )
                            )
                    if pairs:
                        st = summarize(pairs)
                        blocks.append(st["raw"]["median"] - st["processed"]["median"])
                    hits = Counter()
                    for i, added in db.execute(
                        "select left_index, inserted from intervals where run_id=? and inserted>0",
                        (rid,),
                    ):
                        hits["estimates"] += added
                        for key, mask in [
                            ("touch_1s", flags),
                            ("touch_1to3s", large),
                            ("position_diff_gt10", pos_flags),
                        ]:
                            if mask.intersection(range(i - 1, i + 3)):
                                hits[key] += added
                    impact[split].update(hits)
                    if split in ("train", "validation"):
                        impact[split].update(training_exposure(p, flags, keys))
                    perrun.append(
                        dict(
                            **label,
                            paired=len(pairs),
                            processed_bad=sum(a > 10 for a, b in pairs),
                            raw_bad=sum(b > 10 for a, b in pairs),
                            offset_over10=len(pos_flags),
                            estimates=hits["estimates"],
                            affected=hits["touch_1s"],
                        )
                    )
    totals.update(
        dict(
            position_median=median(position),
            alt_abs_median=median(alt),
            runs_paired=len(blocks),
            raw_lower_median=sum(d < -1e-6 for d in blocks),
            processed_lower_median=sum(d > 1e-6 for d in blocks),
        )
    )
    report = dict(
        seams=seams,
        counts=totals,
        groups={k: summarize(v) for k, v in groups.items()},
        exposure=impact,
    )
    csv_out("runs.csv", perrun)
    csv_out(
        "outliers.csv", sorted(outliers, key=lambda v: -max(v["processed"], v["raw"]))
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    (OUT / "review.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__CASE__", json.dumps(case))
        .replace("__GROUPS__", json.dumps(report["groups"]))
    )
    print(seams)
    print(totals, dict(impact))
    for k in [
        "1s",
        "2s",
        "3s",
        "exact",
        "positions_close",
        "train",
        "validation",
        "test",
    ]:
        print(k, report["groups"][k])


if __name__ == "__main__":
    main()
