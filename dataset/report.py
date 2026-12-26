"""Summarize continuity and generate a local, self-contained review for every run."""

from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import csv, json
from .loader import DATASET, connect, fixes, moving, policy_history, windows
from reconstruct import displacement


def continuity(rows):
    chain = 0
    span = 0
    out = Counter(moving_s=0, long_s=0, windows=0)
    for a, b in pairwise(rows):
        if moving(a, b):
            chain += 1
            dt = b["time_s"] - a["time_s"]
            span += dt
            out["moving_s"] += dt
            if chain >= 12:
                out["windows"] += 1
                out["long_s"] += span if chain == 12 else dt
        else:
            chain = span = 0
    return out


def write(name, records):
    with (DATASET / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summary():
    groups = defaultdict(Counter)
    gaps = defaultdict(Counter)
    manifest = []
    view = []
    checks = []
    examples = {}
    with connect() as db:
        for run in db.execute("SELECT * FROM runs ORDER BY day,session_id,run_number"):
            rid = run["run_id"]
            rows = list(fixes(db, rid, assisted=True))
            obs = [r for r in rows if r["observed"]]
            rep = Counter(
                runs=1,
                with_inserts=int(len(obs) < len(rows)),
                original=len(obs),
                added=len(rows) - len(obs),
            )
            for mode, subset in [("before", obs), ("after", rows)]:
                rep.update({mode + "_" + k: v for k, v in continuity(subset).items()})
            for group in [
                ("source", run["source"]),
                ("split", run["split"]),
                ("resort", run["resort"] or "Phone"),
            ]:
                groups[group].update(rep)
            manifest.append({**dict(run), **rep})
            if run["split"] == "train" and not examples:
                for w in windows(db, rid, assisted=True):
                    if any(not r["observed"] for r in w[5:]) and all(
                        r["observed"] for r in w[:5]
                    ):
                        history = policy_history(db, rid, w[4]["time_s"])
                        if history:
                            examples = dict(
                                run_id=rid,
                                cutoff=w[4]["time_s"],
                                history=history,
                                offline_future=[
                                    {
                                        k: r[k]
                                        for k in (
                                            "time_s",
                                            "speed_mps",
                                            "bearing_deg",
                                            "observed",
                                            "heading_risk_deg",
                                        )
                                    }
                                    for r in w[5:]
                                ],
                            )
                            break
            for g in db.execute(
                "SELECT * FROM intervals WHERE run_id=? AND dt_s>1.2", (rid,)
            ):
                i = g["left_index"]
                segment = rows[obs[i]["seq"] : obs[i + 1]["seq"] + 1]
                duration = g["dt_s"]
                label = next(
                    (f"{n}s" for n in (2, 3) if abs(duration - n) <= 0.2), "other"
                )
                v = gaps[run["source"], label]
                v.update(
                    dict(
                        total=1,
                        filled=int(bool(g["inserted"])),
                        inserted=g["inserted"],
                        elapsed_s=duration,
                        recovered_moving_s=continuity(segment)["moving_s"],
                    )
                )
                if not g["inserted"]:
                    v[g["status"]] += 1
            if not rows:
                view.append(
                    [
                        run["day"],
                        run["resort"],
                        run["run_number"],
                        run["split"],
                        [],
                        run["session_id"],
                    ]
                )
                continue
            samples = []
            ref = rows[0]
            for r in rows:
                pos = displacement((0, ref["lat"], ref["lon"]), (0, r["lat"], r["lon"]))
                samples.append(
                    [
                        round(r["time_s"] - ref["time_s"], 3),
                        round(pos.real, 2),
                        round(pos.imag, 2),
                        round(r["speed_mps"], 2),
                        round(r["bearing_deg"], 2),
                        None if r["observed"] else round(r["heading_risk_deg"], 2),
                    ]
                )
            view.append(
                [
                    run["day"],
                    run["resort"],
                    run["run_number"],
                    run["split"],
                    samples,
                    run["session_id"],
                ]
            )
            for a, b in pairwise(rows):
                if not moving(a, b):
                    continue
                delta = displacement((0, a["lat"], a["lon"]), (0, b["lat"], b["lon"]))
                avg = sum(complex(r["east_mps"], r["north_mps"]) for r in (a, b)) / 2
                error = abs(delta - avg * (b["time_s"] - a["time_s"]))
                checks.append(
                    (bool(a["observed"] and b["observed"]), error, rid, a["time_s"])
                )
    write("runs.csv", manifest)
    table = [dict(group=k, label=v, **stats) for (k, v), stats in groups.items()]
    write("coverage.csv", table)
    write(
        "gaps.csv",
        [
            dict(
                source=k,
                length=v,
                **{
                    n: s[n]
                    for n in [
                        "total",
                        "filled",
                        "inserted",
                        "edge",
                        "unsupported",
                        "quality",
                        "elapsed_s",
                        "recovered_moving_s",
                    ]
                },
            )
            for (k, v), s in gaps.items()
        ],
    )
    write(
        "consistency.csv",
        [
            dict(run_id=rid, start_s=t, measured_only=flag, mismatch_m=err)
            for flag, err, rid, t in sorted(checks, key=lambda r: -r[1])
        ],
    )
    for obs in [True, False]:
        subset = sorted((e, r, t) for flag, e, r, t in checks if flag == obs)
        print(
            "observed pair" if obs else "includes estimate",
            len(subset),
            "median/p95/max m",
            *[round(subset[int((len(subset) - 1) * q)][0], 3) for q in (0.5, 0.95, 1)],
        )
        print("largest mismatch", subset[-1])
    if not examples:
        raise ValueError("No policy example found")
    (DATASET / "window.json").write_text(json.dumps(examples, indent=2))
    template = Path(__file__).with_suffix(".in").read_text()
    (DATASET / "review.html").write_text(
        template.replace(
            "__DATA__",
            json.dumps(view, separators=(",", ":"), allow_nan=False).replace(
                "<", "\\u003c"
            ),
        )
    )


if __name__ == "__main__":
    summary()
