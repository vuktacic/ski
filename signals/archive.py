"""Export quality-filtered turn candidates for every run in the frozen archive."""

import csv
import json
from pathlib import Path
from dataset.loader import connect
from dataset.quality import FROZEN, OUT, digest
from local_paths import TURNS
from reconstruct import displacement
from .turns import detect, summarize

TARGET = TURNS / "v1"
FIELDS = "first last start_s end_s swing_deg duration_s length_m radius_m entry_mps exit_mps loss_mps curvature_cv inferred_fixes max_heading_risk_deg bounded review_flags heading_evidence".split()


def candidates(rows, assisted):
    """Split at every rejected row, retaining original sequence numbers."""
    points = []
    for r in rows:
        if not assisted and not r["observed"]:
            continue
        # Keep a barrier even when the next accepted fix is within 1 second.
        points.append(
            dict(
                seconds_elapsed=r["time_s"] - rows[0]["time_s"],
                bearing=r["bearing_deg"],
                speed=r["speed_mps"] if r["eligible"] else 0,
                observed=r["observed"],
                heading_risk_deg=r["heading_risk_deg"],
                bearingAccuracy=r.get("accuracy"),
                seq=r["seq"],
            )
        )
    for a in detect(points):
        first, last = points[a["first"]]["seq"], points[a["last"]]["seq"]
        span = rows[first : last + 1]
        assert all(r["eligible"] and (assisted or r["observed"]) for r in span)
        yield dict(
            a,
            first=first,
            last=last,
            review_flags=",".join(
                sorted({v for r in span for v in r["reasons"].split(",") if v})
            ),
        )


def write(name, records):
    with (TARGET / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def compact(a):
    return [round(a[k], 6) if isinstance(a[k], float) else a[k] for k in FIELDS]


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    if digest(FROZEN) != manifest["frozen_sha256"]:
        raise ValueError("Frozen database hash mismatch")
    TARGET.mkdir(exist_ok=True, parents=True)
    detail = []
    summary = []
    view = []
    with connect(FROZEN) as db:
        for run in db.execute("select * from runs order by day,session_id,run_number"):
            meta = {
                k: run[k]
                for k in ("run_id", "source", "day", "resort", "run_number", "split")
            }
            rows = [
                dict(r)
                for r in db.execute(
                    "select * from assessed where run_id=? order by seq",
                    (run["run_id"],),
                )
            ]
            points = []
            for r in rows:
                if run["source"] == "phone" and r["observed"]:
                    r["accuracy"] = json.loads(r["raw_json"]).get("bearingAccuracy")
                z = displacement(
                    (0, rows[0]["lat"], rows[0]["lon"]), (0, r["lat"], r["lon"])
                )
                points.append([round(z.real, 2), round(z.imag, 2), r["observed"]])
            item = dict(meta, points=points)
            for mode in ["observed", "assisted"]:
                arcs = list(candidates(rows, mode == "assisted"))
                stats = summarize(arcs)
                stats.update(
                    with_estimates=sum(a["inferred_fixes"] > 0 for a in arcs),
                    review_flagged=sum(bool(a["review_flags"]) for a in arcs),
                )
                summary.append(dict(meta, mode=mode, **stats))
                detail.extend(
                    dict(meta, mode=mode, arc=i, **a) for i, a in enumerate(arcs, 1)
                )
                item[mode] = dict(stats=stats, arcs=list(map(compact, arcs)))
            view.append(item)
    write("arcs.csv", detail)
    write("runs.csv", summary)
    payload = json.dumps(
        dict(fields=FIELDS, runs=view), allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".in").read_text()
    (TARGET / "review.html").write_text(template.replace("__DATA__", payload))
    for source in ("slopes", "phone"):
        for mode in ("observed", "assisted"):
            rs = [r for r in summary if r["source"] == source and r["mode"] == mode]
            print(
                source,
                mode,
                len(rs),
                "empty",
                sum(not r["candidates"] for r in rs),
                {
                    k: sum(r[k] for r in rs)
                    for k in (
                        "candidates",
                        "bounded",
                        "with_estimates",
                        "review_flagged",
                    )
                },
            )


if __name__ == "__main__":
    main()
