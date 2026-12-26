"""Apply the frozen checkpoint once per source run, then verify before publication."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib, json, sqlite3, re
from math import degrees, cos, radians, hypot, isfinite
from pathlib import Path

from tempfile import TemporaryDirectory
from local_paths import DATASET, RECONSTRUCTION
from reconstruct import archives, sessions, runs, velocity
from sensor_audit import recordings
from masking import observed, usable
from .loader import DB


@dataclass
class Run:
    source: str
    session: str
    number: int
    day: str
    resort: str | None
    split: str
    points: list
    raw: list

    @property
    def key(self):
        return f"{self.source}/{self.session}/{self.number}"


def sources():
    split = json.loads((RECONSTRUCTION / "split.json").read_text())
    for path in archives():
        for meta, t in sessions(path):
            day = meta.get("start")[:10]
            for n, (_, p) in enumerate(runs(meta, t["GPS"]), 1):
                yield Run(
                    "slopes",
                    meta.get("identifier"),
                    n,
                    day,
                    meta.get("locationName"),
                    split[day],
                    p,
                    p,
                )
    for n, (name, s) in enumerate(recordings(), 1):
        raw = s["LocationGps"]
        p = [
            tuple(
                row[k]
                for k in (
                    "seconds_elapsed",
                    "latitude",
                    "longitude",
                    "altitude",
                    "bearing",
                    "speed",
                )
            )
            for row in raw
        ]
        stamp = re.search(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", name)[0]
        yield Run("phone", stamp, n, stamp[:10], None, "exploratory", p, raw)


def classify(points, i, patterns):
    dt = points[i + 1][0] - points[i][0]
    if dt < 0:
        raise ValueError("Unordered source")
    if dt == 0:
        return "duplicate"
    if dt < 0.8:
        return "short"
    if dt <= 1.2:
        return "native"
    if not i or i + 2 >= len(points):
        return "edge"
    four = points[i - 1 : i + 3]
    if observed(four) not in patterns:
        return "unsupported"
    if not usable(four):
        return "quality"
    return "eligible"


def insert(db, run, net):
    pts = run.points
    db.execute(
        "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
        (
            run.key,
            run.source,
            run.session,
            run.number,
            run.day,
            run.resort,
            run.split,
            "unix" if run.source == "slopes" else "elapsed",
            len(pts),
        ),
    )
    rows = []
    intervals = []
    extra = defaultdict(list)
    for e in net.gaps(pts, Counter()):
        extra[e["after_index"]].append(e)
    for i, p in enumerate(pts):
        t, lat, lon, alt, bearing, speed = p[:6]
        v = velocity(p) if 0 <= bearing < 360 else None
        rows.append(
            (
                run.key,
                len(rows),
                t,
                1,
                i,
                None,
                None,
                lat,
                lon,
                alt,
                speed,
                bearing,
                v.real if v is not None else None,
                v.imag if v is not None else None,
                None,
                None,
                json.dumps(run.raw[i], allow_nan=False),
            )
        )
        if i + 1 == len(pts):
            continue
        dt = pts[i + 1][0] - t
        status = classify(pts, i, net.ck["patterns"])
        estimates = extra.pop(i, [])
        if status == "eligible":
            if len(estimates) != round(dt) - 1:
                raise ValueError("Incomplete gap prediction")
            status = "filled"
        elif estimates:
            raise ValueError("Unexpected estimate")
        intervals.append((run.key, i, i + 1, dt, status, len(estimates)))
        for e in estimates:
            y = lat + degrees(e["north_m"] / 6371000)
            x = lon + degrees(e["east_m"] / (6371000 * cos(radians(lat))))
            u, v = e["east_mps"], e["north_mps"]
            if not t < e["time"] < pts[i + 1][0] or not all(
                map(isfinite, [y, x, u, v, e["heading_risk_deg"]])
            ):
                raise ValueError("Invalid estimate")
            rows.append(
                (
                    run.key,
                    len(rows),
                    e["time"],
                    0,
                    None,
                    i,
                    i + 1,
                    y,
                    x,
                    None,
                    hypot(u, v),
                    e["bearing_deg"],
                    u,
                    v,
                    e["heading_risk_deg"],
                    net.name,
                    None,
                )
            )
    if extra:
        raise ValueError("Unmatched predictions")
    db.executemany("INSERT INTO fixes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.executemany("INSERT INTO intervals VALUES (?,?,?,?,?,?)", intervals)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    from experiments.probability.infer import Predictor, CHECKPOINT, torch
    from .verify import verify

    torch.set_num_threads(1)
    net = Predictor()
    DATASET.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATASET) as folder:
        temp = Path(folder) / DB.name
        db = sqlite3.connect(temp)
        try:
            db.executescript(Path(__file__).with_name("schema.sql").read_text())
            metadata = dict(
                version="1",
                checkpoint=net.name,
                sha256=digest(CHECKPOINT),
                patterns=net.ck["patterns"],
                split=digest(RECONSTRUCTION / "split.json"),
                inputs={p.name: digest(p) for p in Path("data").glob("*.zip")},
            )
            db.executemany(
                "INSERT INTO metadata VALUES (?,?)",
                [(k, json.dumps(v)) for k, v in metadata.items()],
            )
            for run in sources():
                insert(db, run, net)
            db.commit()
        finally:
            db.close()
        verify(temp)
        temp.replace(DB)
    print(DB)


if __name__ == "__main__":
    main()
