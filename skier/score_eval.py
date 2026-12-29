"""Score the full manifest, including early stops, without rerunning physics."""

import argparse
import json
from collections import Counter
from statistics import median

import numpy as np

from signals.turns import detect

from .evaluate import OUT


def sample(frames, times):
    """Interpolate simulated velocity at the exact elapsed GPS timestamps."""
    if times[-1] > frames[-1, 0]:
        return None
    return np.column_stack(
        [times, *(np.interp(times, frames[:, 0], frames[:, i]) for i in (4, 5))]
    )


def profile(windows):
    speeds, rates, arcs = [], [], []
    for window in windows:
        t, x, y = window.T
        speed = np.hypot(x, y)
        yaw = np.degrees(np.arctan2(x, y)) % 360
        speeds.extend(speed[1:])
        rates.append(np.abs((np.diff(yaw) + 180) % 360 - 180).sum() / t[-1])
        points = [
            {"seconds_elapsed": a, "bearing": b, "speed": c}
            for a, b, c in zip(t, yaw, speed)
        ]
        arcs.extend(
            a
            for a in detect(points)
            if a["bounded"]
            and a["last"] - a["first"] >= 2
            and abs(a["swing_deg"]) >= 20
        )
    return {
        "windows": len(windows),
        "speed_mps": median(speeds) if speeds else None,
        "heading_deg_s": median(rates) if rates else None,
        "turns": len(arcs),
        "left": sum(a["side"] == "L" for a in arcs),
        "radius_m": median(a["radius_m"] for a in arcs) if arcs else None,
        "duration_s": median(a["duration_s"] for a in arcs) if arcs else None,
    }


def outcome(run):
    f = np.array(run["frames"])
    ticks = min(150, (len(f) + 3) // 4)
    complete = bool(f[-1, 0] >= 30)
    flags = len(run["flag_frames"])
    overrides = sum(i < ticks for i in run["guard_ticks"])
    return {
        "complete": complete,
        "clear": complete and not flags,
        "flags": flags,
        "ticks": ticks,
        "overrides": overrides,
        "drop": run["metrics"]["drop"],
        "seconds": float(f[-1, 0]),
        "first_flag": next(iter(run["flag_frames"]), None),
    }


def summarize(rows):
    return dict(
        attempts=len(rows),
        complete=sum(r["complete"] for r in rows),
        clear=sum(r["clear"] for r in rows),
        flagged=sum(bool(r["flags"]) for r in rows),
        initial_flags=sum(r["first_flag"] == 0 for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("ticks", "overrides", "flags")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assisted", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    folder = OUT
    if args.assisted or args.full:
        from .assisted import output_folder

        folder = output_folder(args.full) / "evaluation"
    data = json.loads((folder / "manifest.json").read_text())
    records = {}
    measured = []
    simulated = []
    counts = Counter()
    for key, item in data["starts"].items():
        gps = np.array(item["gps"])
        pairs = []
        clear = 0
        for seed in data["seeds"]:
            name = f"{key}-{seed}"
            run = json.loads((folder / f"{name}.json").read_text())
            r = outcome(run)
            records[name] = dict(r, development=item["development"])
            clear += r["clear"]
            m = sample(np.array(run["frames"]), gps[:, 0])
            if m is not None:
                pairs.append(m)
        counts[clear] += 1
        if len(pairs) == len(data["seeds"]):
            measured.append(gps[:, [0, 3, 4]])
            simulated.extend(pairs)
    report = {
        "all": summarize(list(records.values())),
        "new": summarize([r for r in records.values() if not r["development"]]),
        "clear_per_start": dict(counts),
        "recorded": profile(measured),
        "simulated": profile(simulated),
    }
    print(json.dumps(report, indent=2))
    (folder / "scores.json").write_text(
        json.dumps(dict(report, runs=records), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
