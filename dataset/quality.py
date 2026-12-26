"""Build the local, immutable v1 offline quality mask. No source rows are deleted."""

from collections import Counter, defaultdict
from itertools import pairwise
import json, sqlite3
from math import isfinite
from tempfile import TemporaryDirectory
from pathlib import Path
from .loader import DB, DATASET, connect, fixes
from .build import digest
from .report import continuity
from .verify import verify
from reconstruct import displacement

OUT = DATASET / "v1"
FROZEN = OUT / "ski.sqlite"
RULES = dict(
    speed_min=5,
    speed_max=45,
    mismatch_mps=10,
    speed_change_mps2=10,
    acceleration_review_mps2=15,
    heading_risk_deg=10,
    ascent_seconds=20,
    ascent_m=15,
)
REVIEW = {"rapid_turn", "ascent_review"}


def point(r):
    return (r["time_s"], r["lat"], r["lon"])


def mark(rows):
    flags = [set() for r in rows]
    obs = [i for i, r in enumerate(rows) if r["observed"]]
    for i, r in enumerate(rows):
        if not RULES["speed_min"] <= r["speed_mps"] <= RULES["speed_max"]:
            flags[i].add("slow" if r["speed_mps"] < 5 else "speed")
        if not 0 <= r["bearing_deg"] < 360:
            flags[i].add("bearing")
        if not r["observed"] and (
            r["heading_risk_deg"] is None
            or not isfinite(r["heading_risk_deg"])
            or r["heading_risk_deg"] > RULES["heading_risk_deg"]
        ):
            flags[i].add("uncertain")
    for i, j in pairwise(obs):
        if rows[i]["time_s"] == rows[j]["time_s"]:
            flags[i].add("duplicate")
            flags[j].add("duplicate")
    # A sustained climb can indicate a lift, but altitude drift and uphill gliding
    # make it unsafe to classify solely from elevation. Keep this as a review flag.
    for k, i in enumerate(obs):
        for j in obs[k + 1 :]:
            dt = rows[j]["time_s"] - rows[i]["time_s"]
            if dt > RULES["ascent_seconds"] + 3:
                break
            if dt >= RULES["ascent_seconds"]:
                if rows[j]["altitude_m"] - rows[i]["altitude_m"] >= RULES[
                    "ascent_m"
                ] and all(
                    b["time_s"] - a["time_s"] <= 3.2
                    for a, b in pairwise(rows[i : j + 1])
                ):
                    for f in flags[i : j + 1]:
                        f.add("ascent_review")
                break

    def check(i, j, indices):
        a, b = rows[i], rows[j]
        dt = b["time_s"] - a["time_s"]
        if not (0.8 <= dt <= 3.2) or any(
            flags[k] & {"slow", "speed", "bearing"} for k in (i, j)
        ):
            return
        u, v = [complex(r["east_mps"], r["north_mps"]) for r in (a, b)]
        for k in indices:
            if (
                abs(displacement(point(a), point(b)) / dt - (u + v) / 2)
                > RULES["mismatch_mps"]
            ):
                flags[k].add("mismatch")
            if abs(abs(v) - abs(u)) / dt > RULES["speed_change_mps2"]:
                flags[k].add("speed_jump")
            if abs(v - u) / dt > RULES["acceleration_review_mps2"]:
                flags[k].add("rapid_turn")

    for i, j in pairwise(obs):
        check(i, j, (i, j))
    for i, r in enumerate(rows):
        if r["observed"]:
            continue
        k = r["left_index"]
        if not 1 <= k < len(obs) - 2:
            raise ValueError("Missing model context")
        if any(flags[j] - REVIEW for j in obs[k - 1 : k + 3]):
            flags[i].add("bad_context")
    for i, j in pairwise(range(len(rows))):
        if not (rows[i]["observed"] and rows[j]["observed"]):
            check(i, j, [k for k in (i, j) if not rows[k]["observed"]])
    return flags


def annotate(db):
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE quality(run_id TEXT, seq INTEGER, eligible INTEGER NOT NULL, reasons TEXT NOT NULL,
        PRIMARY KEY(run_id,seq), FOREIGN KEY(run_id,seq) REFERENCES fixes);
    CREATE VIEW assessed AS SELECT f.*,q.eligible,q.reasons FROM fixes f JOIN quality q USING(run_id,seq);
    """)
    counts = Counter()
    totals = defaultdict(Counter)
    for rec in db.execute("SELECT * FROM runs"):
        rid = rec["run_id"]
        rows = list(fixes(db, rid, assisted=True))
        flags = mark(rows)
        db.executemany(
            "INSERT INTO quality VALUES (?,?,?,?)",
            [
                (rid, i, int(not (f - REVIEW)), ",".join(sorted(f)))
                for i, f in enumerate(flags)
            ],
        )
        for f in flags:
            counts.update(f)
        for mode in ["observed", "assisted"]:
            before = []
            after = []
            for r, f in zip(rows, flags):
                if mode == "observed" and not r["observed"]:
                    continue
                before.append(r)
                after.append(r if not (f - REVIEW) else dict(r, speed_mps=0))
            c = Counter(
                runs=1,
                rows=len(before),
                eligible=sum(5 <= r["speed_mps"] <= 45 for r in after),
            )
            for name, stream in [("before", before), ("after", after)]:
                c.update({name + "_" + k: v for k, v in continuity(stream).items()})
            for group in (rec["source"], rec["split"], rec["resort"]):
                if group:
                    totals[group, mode].update(c)
    db.execute("insert into metadata values ('quality_v1',?)", (json.dumps(RULES),))
    db.commit()
    if (
        db.execute("select count(*) from assessed").fetchone()[0]
        != db.execute("select count(*) from fixes").fetchone()[0]
    ):
        raise ValueError("Incomplete quality mask")
    return dict(counts), [dict(group=g, mode=m, **c) for (g, m), c in totals.items()]


def main():
    OUT.mkdir(exist_ok=True)
    if FROZEN.exists():
        raise FileExistsError("Refusing to replace frozen v1")
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / FROZEN.name
        dest = sqlite3.connect(path)
        try:
            with connect() as src:
                src.backup(dest)
            counts, coverage = annotate(dest)
        finally:
            dest.close()
        verify(path)
        write_v1(coverage)
        (OUT / "manifest.json").write_text(
            json.dumps(
                dict(
                    version="v1",
                    source_sha256=digest(DB),
                    frozen_sha256=digest(path),
                    rules=RULES,
                    review_only=sorted(REVIEW),
                    flag_counts=counts,
                ),
                indent=2,
            )
        )
        path.replace(FROZEN)
        print(counts)


def write_v1(coverage):
    import csv

    with (OUT / "coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage[0]))
        w.writeheader()
        w.writerows(coverage)


if __name__ == "__main__":
    main()
