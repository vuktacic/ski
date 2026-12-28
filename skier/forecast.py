"""Past-only horizontal forecasts on a common set of measured Slopes windows."""

import csv
from math import atan2, cos, radians, sin

import numpy as np
from pyproj import Geod

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from local_paths import ARTIFACTS

OUT = ARTIFACTS / "forecast"
GEOD = Geod(ellps="WGS84")
MODELS = ("straight", "arc", "accelerating_arc")


def forecast(previous, current, t):
    """Endpoint displacements in metres, east + i*north. Bearings clockwise from north."""
    dt = current["time_s"] - previous["time_s"]
    v = current["speed_mps"]
    u = previous["speed_mps"]
    heading = radians(current["bearing_deg"])
    direction = complex(sin(heading), cos(heading))
    angle = radians(previous["bearing_deg"]) - heading
    k = atan2(sin(angle), cos(angle)) / (dt * (v + u) / 2)
    a = (v - u) / dt
    t = np.asarray(t, dtype=float)
    moving = np.minimum(t, -v / a) if a < 0 else t

    def arc(s):
        half = k * s / 2
        return direction * s * np.sinc(half / np.pi) * np.exp(1j * half)

    return np.stack(
        [direction * v * t, arc(v * t), arc(moving * (v + 0.5 * a * moving))]
    )


def measured_path(window):
    _, current, *future = window
    t = np.array([f["time_s"] - current["time_s"] for f in future])
    if np.max(abs(t - np.arange(1, 11))) > 0.1:
        return None
    az, _, dist = GEOD.inv(
        [current["lon"]] * 10,
        [current["lat"]] * 10,
        [f["lon"] for f in future],
        [f["lat"] for f in future],
    )
    measured = np.array(dist) * np.exp(1j * np.radians(90 - np.array(az)))
    return t, measured


def evaluate(window):
    path = measured_path(window)
    if path is None:
        return None
    t, measured = path
    return abs(forecast(window[0], window[1], t) - measured)


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with connect(FROZEN) as db:
        for split in ("train", "validation"):
            samples = []
            days = set()
            runs = set()
            for run in db.execute(
                "SELECT * FROM runs WHERE source='slopes' AND split=? ORDER BY run_id",
                (split,),
            ):
                for w in quality_windows(db, run["run_id"], size=12):
                    e = evaluate(w)
                    if e is not None:
                        samples.append(e)
                        days.add(run["day"])
                        runs.add(run["run_id"])
            errors = np.stack(samples)
            for j, name in enumerate(MODELS):
                for h, values in enumerate(errors[:, j, :].T, 1):
                    rows.append(
                        {
                            "split": split,
                            "model": name,
                            "seconds": h,
                            "windows": len(values),
                            "runs": len(runs),
                            "days": len(days),
                            "median_m": np.median(values),
                            "mean_m": values.mean(),
                            "p90_m": np.percentile(values, 90),
                        }
                    )
            print(split, len(samples), len(runs), len(days))
            print(np.median(errors, axis=0).round(2))
    with (OUT / "baseline.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report()
