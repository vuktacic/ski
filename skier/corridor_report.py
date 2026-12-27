"""Summarize saved simulations without rerunning MuJoCo."""

import csv
import json
from pathlib import Path

import numpy as np

from .corridors import MODES, ROOT


def report():
    index = json.loads((ROOT / "index.json").read_text())
    results = [json.loads((ROOT / f).read_text()) for f in index["files"]]
    valid = [r for r in results if "modes" in r]
    print("skipped", len(results) - len(valid))
    with (ROOT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "day",
                "run",
                "seq",
                "mode",
                "samples",
                "within10",
                "within20",
                "within30",
                "blocked",
                "unknown",
                "mean_m",
                "peak_m",
                "end_m",
                "air_s",
                "duration_s",
                "skip",
            ]
        )
        for r in results:
            if "skip" in r:
                writer.writerow([r["day"], r["run"]] + [""] * 13 + [r["skip"]])
                continue
            for mode in ("reference", *MODES):
                s = r["reference"] if mode == "reference" else r["modes"][mode]["stats"]
                writer.writerow(
                    [r["day"], r["run"], r["seq"], mode]
                    + [
                        s.get(k)
                        for k in (
                            "count",
                            "in10",
                            "in20",
                            "in30",
                            "blocked",
                            "unknown",
                            "mean",
                            "peak",
                            "final",
                            "air_s",
                            "duration",
                        )
                    ]
                    + [""]
                )
    for mode in ("reference", *MODES):
        stats = [
            r["reference"] if mode == "reference" else r["modes"][mode]["stats"]
            for r in valid
        ]
        print(
            mode,
            {
                k: sum(s[k] for s in stats)
                for k in ("count", "in10", "in20", "in30", "blocked", "unknown")
            },
            "fully inside",
            sum(s["count"] == s["in20"] for s in stats),
        )
        if mode != "reference":
            print(
                "median error, air, max air, shortest",
                np.median([s["mean"] for s in stats]),
                np.median([s["air_s"] for s in stats]),
                max(s["air_s"] for s in stats),
                min(s["duration"] for s in stats),
            )
    valid.sort(
        key=lambda r: (
            r["modes"]["canopy"]["stats"]["in20"]
            - r["modes"]["corridor"]["stats"]["in20"]
        )
    )
    (ROOT / "review.html").write_text(
        Path(__file__)
        .with_suffix(".in")
        .read_text()
        .replace("__DATA__", json.dumps(valid, separators=(",", ":")))
    )


if __name__ == "__main__":
    report()
