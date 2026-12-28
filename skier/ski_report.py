"""Compare the coupled pair with the stage 1 free skier on identical starts."""

import csv
import json
from pathlib import Path

import numpy as np

from .avoidance_report import OUT as BASE
from .avoidance_report import merge, metrics

OUT = BASE.parent / "skis"


def report():
    index = json.loads((BASE / "index.json").read_text())
    if index != json.loads((OUT / "index.json").read_text()):
        raise ValueError("Map or starts differ")
    results = []
    rows = []
    for name in index["files"]:
        old, new = [json.loads((d / name).read_text()) for d in (BASE, OUT)]
        if old.get("skip") != new.get("skip"):
            raise ValueError("Mismatched exclusions")
        if "skip" in old:
            continue
        run = merge(old, new)
        results.append(run)
        for row in metrics(run):
            if row["mode"] == "skis":
                a = np.array(run["modes"]["skis"]["frames"])
                row.update(
                    peak_lean_deg=max(abs(a[:, 9])),
                    peak_slip_deg=max(abs(a[:, 11])),
                    peak_roll_error=max(abs(a[:, 15])),
                )
                # Playback only needs the centre and pose.
                run["modes"]["skis"]["frames"] = a[:, :17].tolist()
            rows.append(row)
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
    for key in ["avoid", "skis"]:
        group = [r for r in rows if r["mode"] == key]
        print(
            key,
            len(group),
            "clear",
            sum(r["blocked"] + r["unknown"] == 0 for r in group),
            "clear and moving",
            sum(r["blocked"] + r["unknown"] + r["slow"] == 0 for r in group),
        )
        for field in [
            "speed",
            "end_speed",
            "drop",
            "air_s",
            "one_ski_s",
            "blocked",
            "unknown",
            "slow",
            "pad_hits",
            "peak_lean_deg",
            "peak_slip_deg",
            "peak_roll_error",
            "penetration_m",
        ]:
            if field in group[0]:
                vals = [r[field] for r in group]
                print(field, np.round([np.median(vals), max(vals), sum(vals)], 4))
    (OUT / "review.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace(
            "__DATA__", json.dumps(results, separators=(",", ":"), allow_nan=False)
        )
    )


if __name__ == "__main__":
    report()
