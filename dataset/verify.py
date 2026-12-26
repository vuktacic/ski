"""Read-only archive reconciliation and comparison with previous sidecars."""

import json
from collections import Counter
from itertools import pairwise
from math import isclose
from pathlib import Path
from reconstruct import displacement
from local_paths import RECONSTRUCTION
from .loader import DB, connect, fixes
from .build import sources, classify, digest


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify(path=DB):
    stats = Counter()
    previous = {
        part: iter(
            (RECONSTRUCTION / f"probability/{part}_estimates.jsonl")
            .read_text()
            .splitlines()
        )
        for part in ("train", "validation")
    }
    with connect(path) as db:
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok", "sqlite")
        require(not db.execute("pragma foreign_key_check").fetchall(), "foreign keys")
        meta = {k: json.loads(v) for k, v in db.execute("SELECT * FROM metadata")}
        require(
            meta["sha256"]
            == digest(
                RECONSTRUCTION / "probability/runs" / (meta["checkpoint"] + ".pt")
            ),
            "checkpoint",
        )
        require(meta["split"] == digest(RECONSTRUCTION / "split.json"), "split")
        require(
            meta["inputs"] == {p.name: digest(p) for p in Path("data").glob("*.zip")},
            "source archives changed",
        )
        patterns = [tuple(k) for k in meta["patterns"]]
        for s in sources():
            rid = s.key
            run = db.execute("select * from runs where run_id=?", (rid,)).fetchone()
            require(
                run
                and run["source_count"] == len(s.raw)
                and run["split"] == s.split
                and run["day"] == s.day,
                rid,
            )
            data = list(fixes(db, rid, assisted=True))
            obs = [r for r in data if r["observed"]]
            inserted = [r for r in data if not r["observed"]]
            require(
                all(
                    a["time_s"] < b["time_s"]
                    or (a["observed"] and b["observed"] and a["time_s"] == b["time_s"])
                    for a, b in pairwise(data)
                ),
                rid,
            )
            require([r["seq"] for r in data] == list(range(len(data))), rid)
            for i, (row, pt, raw) in enumerate(zip(obs, s.points, s.raw, strict=True)):
                require(
                    row["source_index"] == i
                    and json.loads(row["raw_json"]) == json.loads(json.dumps(raw)),
                    rid,
                )
                require(
                    tuple(
                        row[k]
                        for k in (
                            "time_s",
                            "lat",
                            "lon",
                            "altitude_m",
                            "bearing_deg",
                            "speed_mps",
                        )
                    )
                    == tuple(pt[:6]),
                    rid,
                )
            gaps = list(
                db.execute(
                    "select * from intervals where run_id=? order by left_index", (rid,)
                )
            )
            require(len(gaps) == max(0, len(obs) - 1), rid)
            for i, g in enumerate(gaps):
                a, b = obs[i : i + 2]
                delta = b["time_s"] - a["time_s"]
                status = classify(s.points, i, patterns)
                count = round(delta) - 1 if status == "eligible" else 0
                require(
                    g["left_index"] == i
                    and g["dt_s"] == delta
                    and g["status"] == ("filled" if count else status)
                    and g["inserted"] == count == b["seq"] - a["seq"] - 1,
                    rid,
                )
                for j, r in enumerate(data[a["seq"] + 1 : b["seq"]], 1):
                    require(
                        r["left_index"] == i
                        and r["right_index"] == i + 1
                        and r["model"] == meta["checkpoint"]
                        and r["time_s"] == a["time_s"] + delta * (j / (count + 1)),
                        rid,
                    )
            if s.split in previous:
                rec = json.loads(next(previous[s.split]))
                require(
                    rec["day"] == s.day
                    and rec["track_index"] == stats[s.split]
                    and rec["model"] == meta["checkpoint"],
                    rid,
                )
                for row, e in zip(inserted, rec["estimates"], strict=True):
                    pos = displacement(
                        s.points[row["left_index"]], (None, row["lat"], row["lon"])
                    )
                    require(
                        row["left_index"] == e["after_index"]
                        and row["time_s"] == e["time"]
                        and abs(pos - complex(e["east_m"], e["north_m"])) < 1e-6
                        and all(
                            isclose(row[k], e[k], abs_tol=1e-6)
                            for k in (
                                "heading_risk_deg",
                                "east_mps",
                                "north_mps",
                                "bearing_deg",
                            )
                        ),
                        rid,
                    )
                    stats["prior_matches"] += 1
            stats[s.split] += 1
            stats["runs"] += 1
            stats["observed"] += len(obs)
            stats["inserted"] += len(inserted)
        require(
            all(next(it, None) is None for it in previous.values()), "orphan estimates"
        )
        require(
            stats["runs"] == db.execute("select count(*) from runs").fetchone()[0],
            "extra runs",
        )
    print("Verified", dict(stats))


if __name__ == "__main__":
    verify()
