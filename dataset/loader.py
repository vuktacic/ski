"""Read the local dataset without creating or modifying it."""

from contextlib import contextmanager
from collections import deque
import sqlite3
from local_paths import DATASET

DB = DATASET / "ski.sqlite"


@contextmanager
def connect(path=DB):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


def fixes(db, run_id, *, assisted=False):
    """Default to source observations. Reconstructed rows use future context."""
    table = "fixes" if assisted else "observations"
    yield from db.execute(
        f"SELECT * FROM {table} WHERE run_id=? ORDER BY time_s,seq", (run_id,)
    )


def moving(a, b):
    return (
        a["run_id"] == b["run_id"]
        and 0.8 <= b["time_s"] - a["time_s"] <= 1.2
        and all(
            5 <= r["speed_mps"] <= 45 and 0 <= r["bearing_deg"] < 360 for r in (a, b)
        )
    )


def windows(db, run_id, size=13, *, assisted=False):
    """Sliding windows of consecutive moving fixes. Assisted is for offline analysis."""
    if size < 2:
        raise ValueError("At least two fixes required")
    q = deque(maxlen=size)
    for row in fixes(db, run_id, assisted=assisted):
        if q and not moving(q[-1], row):
            q.clear()
        q.append(row)
        if len(q) == size:
            yield tuple(q)


def policy_history(db, run_id, through_s, size=5):
    """Past measured kinematics only. Cutoff uses the source time basis."""
    if size < 2:
        raise ValueError("At least two fixes required")
    rows = list(
        db.execute(
            "SELECT run_id,time_s,seq,lat,lon,altitude_m,speed_mps,bearing_deg FROM observations WHERE run_id=? AND time_s<=? ORDER BY time_s DESC,seq DESC LIMIT ?",
            (run_id, through_s, size),
        )
    )[::-1]
    if (
        len(rows) != size
        or not 0 <= through_s - rows[-1]["time_s"] <= 1.2
        or not all(moving(a, b) for a, b in zip(rows, rows[1:]))
    ):
        return None
    return tuple(dict(r) for r in rows)


def quality_windows(db, run_id, size=13, *, assisted=False):
    """Offline v1 windows. Never bridge rejected rows or expose mask flags to a policy."""
    if size < 2:
        raise ValueError("At least two fixes required")
    q = deque(maxlen=size)
    for row in db.execute(
        "SELECT * FROM assessed WHERE run_id=? AND (observed OR ?) ORDER BY seq",
        (run_id, assisted),
    ):
        if not row["eligible"]:
            q.clear()
            continue
        if q and not moving(q[-1], row):
            q.clear()
        q.append(row)
        if len(q) == size:
            yield tuple(q)
