"""Offline same-sign GPS arcs. Run python -m signals.turns [--slopes]."""

from local_paths import TURNS
import argparse
import csv
import json
from itertools import groupby, pairwise
from math import hypot, radians, cos, sqrt, isfinite
from pathlib import Path
from statistics import median

from sensor_audit import recordings
from .curvature import interval

OUT = (TURNS)


def step(a, b):
    if not all(0 <= p["bearing"] < 360 and 5 <= p["speed"] <= 45 for p in (a, b)):
        return None
    if not 0.8 <= b["seconds_elapsed"] - a["seconds_elapsed"] <= 1.2:
        return None
    angle, ds, k = interval(a, b)
    if abs(angle) == 180:
        return None
    return angle, ds, k


def detect(points):
    """Retain weak arcs. A missing, stopped or exactly straight step breaks the arc."""
    steps = [step(a, b) for a, b in pairwise(points)]

    def sign(i):
        s = steps[i]
        return 0 if s is None or s[0] == 0 else (1 if s[0] > 0 else -1)

    for side, indices in groupby(range(len(steps)), key=sign):
        if not side:
            continue
        block = list(indices)
        i, j = block[0], block[-1] + 1
        a, b = points[i], points[j]
        arc = steps[i:j]
        length = sum(ds for _, ds, _ in arc)
        swing = sum(ds * k for _, ds, k in arc)
        curvature = swing / length
        # Distance-weighted relative variation of local curvature.
        cv = (
            sqrt(sum(ds * (k - curvature) ** 2 for _, ds, k in arc) / length)
            / abs(curvature)
            if j - i > 1
            else None
        )
        errors = [p.get("bearingAccuracy") for p in (a, b)]
        sigma = (
            hypot(*errors) if all(e and e > 0 and isfinite(e) for e in errors) else None
        )
        risks = [
            p["heading_risk_deg"]
            for p in points[i : j + 1]
            if not p.get("observed", True)
        ]
        yield dict(
            first=i,
            last=j,
            start_s=a["seconds_elapsed"],
            end_s=b["seconds_elapsed"],
            duration_s=b["seconds_elapsed"] - a["seconds_elapsed"],
            side="L" if side > 0 else "R",
            swing_deg=swing / radians(1),
            length_m=length,
            radius_m=1 / abs(curvature),
            entry_mps=a["speed"],
            exit_mps=b["speed"],
            loss_mps=a["speed"] - b["speed"],
            curvature_cv=cv,
            heading_evidence=abs(swing) / radians(sigma) if sigma else None,
            inferred_fixes=len(risks),
            max_heading_risk_deg=max(risks, default=None),
            bounded=bool(
                i and j < len(steps) and sign(i - 1) == -side and sign(j) == -side
            ),
        )


def summarize(arcs):
    bounded = [a for a in arcs if a["bounded"]]
    result = dict(candidates=len(arcs), bounded=len(bounded))
    for key in ("duration_s", "radius_m", "loss_mps"):
        values = [a[key] for a in bounded]
        mid = median(values) if values else None
        result[key + "_median"] = mid
        result[key + "_mad"] = median(abs(v - mid) for v in values) if values else None
    return result


def phone():
    for n, (_, streams) in enumerate(recordings(), 1):
        points = streams["LocationGps"]
        ref = points[0]

        def local(p):
            x = (
                6371000
                * radians(p["longitude"] - ref["longitude"])
                * cos(radians(ref["latitude"]))
            )
            y = 6371000 * radians(p["latitude"] - ref["latitude"])
            return [round(p["seconds_elapsed"], 3), round(x, 2), round(y, 2)]

        arcs = list(detect(points))
        yield dict(
            run=n, points=list(map(local, points)), arcs=arcs, summary=summarize(arcs)
        )


def merge(points, estimates):
    """Join a single Slopes sidecar by index, checking gap endpoints before use."""
    extra = {}
    for row in estimates:
        i = row["after_index"]
        if not 0 <= i < len(points) - 1 or row["observed"]:
            raise ValueError("Invalid inferred fix")
        start, end = points[i][0], points[i + 1][0]
        if (
            not start < row["time"] < end
            or abs(end - start - row["gap_seconds"]) > 1e-5
        ):
            raise ValueError("Mismatched sidecar")
        extra.setdefault(i, []).append(row)
    for i, p in enumerate(points):
        yield dict(seconds_elapsed=p[0] - points[0][0], bearing=p[4], speed=p[5])
        for r in sorted(extra.get(i, []), key=lambda r: r["time"]):
            yield dict(
                seconds_elapsed=r["time"] - points[0][0],
                bearing=r["bearing_deg"],
                speed=hypot(r["east_mps"], r["north_mps"]),
                observed=False,
                heading_risk_deg=r["heading_risk_deg"],
            )


def slopes():
    from masking import ROOT, tracks

    path = ROOT / "probability/validation_estimates.jsonl"
    with path.open() as f:
        for index, ((day, points), line) in enumerate(
            zip(tracks("validation"), f, strict=True)
        ):
            sidecar = json.loads(line)
            if (day, index) != (sidecar["day"], sidecar["track_index"]):
                raise ValueError("Track mismatch")
            for mode, est in [("observed", []), ("assisted", sidecar["estimates"])]:
                arcs = list(detect(list(merge(points, est))))
                yield dict(run=index, mode=mode, arcs=arcs, summary=summarize(arcs))


def export(name, runs):
    for suffix, rows in [
        (
            "arcs",
            [
                dict(run=r["run"], mode=r.get("mode", "observed"), **a)
                for r in runs
                for a in r["arcs"]
            ],
        ),
        (
            "summary",
            [
                dict(run=r["run"], mode=r.get("mode", "observed"), **r["summary"])
                for r in runs
            ],
        ),
    ]:
        if not rows:
            raise ValueError("No " + suffix)
        with (OUT / f"{name}_{suffix}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slopes",
        action="store_true",
        help="Also compare validation tracks with saved gap estimates",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    data = list(phone())
    export("phone", data)
    template = Path(__file__).with_suffix(".in").read_text()
    (OUT / "review.html").write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False))
    )
    if args.slopes:
        export("validation", list(slopes()))


if __name__ == "__main__":
    main()
