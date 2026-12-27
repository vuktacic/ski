"""Compare map exposure and motion for all matched free-skiing starts."""

import csv
import json
from pathlib import Path

import numpy as np

from .corridors import ROOT

OUT = ROOT.parent / "avoidance"


def merge(base, new):
    if any(base[k] != new[k] for k in ("gps", "bounds", "reference", "seq")):
        raise ValueError("Unmatched starts or map")
    # Each saved grid is cropped to the paths in that experiment.
    west = min(a["west"] for a in (base, new))
    north = max(a["north"] for a in (base, new))
    width = max(a["west"] - west + len(a["grid"][0]) for a in (base, new))
    height = max(north - a["north"] + len(a["grid"]) for a in (base, new))
    grid = np.full((height, width), "4")
    for a in (base, new):
        y, x = north - a["north"], a["west"] - west
        src = np.array([list(row) for row in a["grid"]])
        target = grid[y : y + len(src), x : x + src.shape[1]]
        if np.any((target != "4") & (target != src)):
            raise ValueError("Mismatched mask")
        target[:] = src
    base.update(grid=["".join(row) for row in grid], west=west, north=north)
    base["modes"].update(new["modes"])
    return base


def metrics(run):
    for name, m in run["modes"].items():
        f = np.array(m["frames"])
        s = m["stats"]
        if f[-1, 0] != 20 or len(f) != 401:
            raise ValueError("Incomplete rollout")
        speed = np.linalg.norm(f[:, 4:6], axis=1)
        s.update(
            speed=float(speed.mean()),
            slow=int(sum(speed < 2)),
            drop=float(f[0, 3] - f[-1, 3]),
            end_speed=float(speed[-1]),
        )
        yield {"day": run["day"], "run": run["run"], "mode": name, **s}


def report():
    index = json.loads((ROOT / "index.json").read_text())
    if index != json.loads((OUT / "index.json").read_text()):
        raise ValueError("Check map and run selection")
    results = []
    for f in index["files"]:
        base, new = [json.loads((p / f).read_text()) for p in (ROOT, OUT)]
        if base.get("skip") != new.get("skip"):
            raise ValueError("Mismatched exclusions")
        if "skip" not in base:
            results.append(merge(base, new))
    rows = [r for v in results for r in metrics(v)]
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    def exposure(s):
        return s["blocked"] + s["unknown"]

    for name in results[0]["modes"]:
        rs = [r for r in rows if r["mode"] == name]
        print(
            name,
            {
                k: sum(s[k] for s in rs)
                for k in ("count", "blocked", "unknown", "in20", "slow")
            },
            "clean",
            sum(exposure(s) == 0 for s in rs),
            "median speed/drop",
            np.median([s["speed"] for s in rs]),
            np.median([s["drop"] for s in rs]),
            "min end speed",
            min(s["end_speed"] for s in rs),
        )
    results.sort(
        key=lambda r: (
            exposure(r["modes"]["avoid"]["stats"])
            - exposure(r["modes"]["corridor"]["stats"])
        )
    )
    (OUT / "review.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__DATA__", json.dumps(results, separators=(",", ":")))
    )


if __name__ == "__main__":
    report()
