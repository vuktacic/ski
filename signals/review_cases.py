"""Review isolated two-second masks on measured validation windows."""

from collections import Counter
import json
from math import hypot
from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from local_paths import TURNS
from .turns import step


def reversal(a, b, c):
    def point(p):
        return dict(seconds_elapsed=p[0], bearing=p[4], speed=p[5])

    x, y = step(point(a), point(b)), step(point(b), point(c))
    if x and y and x[0] * y[0] < 0:
        return ("left" if y[0] > 0 else "right", min(abs(x[0]), abs(y[0])))
    return ("none", 0)


def masks(db, net):
    for run in db.execute(
        "SELECT * FROM runs WHERE split='validation' AND source='slopes' ORDER BY day,run_id"
    ):
        rid = run["run_id"]
        start = db.execute(
            "select min(time_s) from assessed where run_id=?", (rid,)
        ).fetchone()[0]
        for w in quality_windows(db, rid, size=5):
            p, a, m, b, n = [
                tuple(
                    r[k]
                    for k in (
                        "time_s",
                        "lat",
                        "lon",
                        "altitude_m",
                        "bearing_deg",
                        "speed_mps",
                    )
                )
                for r in w
            ]
            guesses = list(net.gaps([p, a, b, n], Counter()))
            if len(guesses) != 1:
                continue
            g = guesses[0]
            pred = (
                g["time"],
                None,
                None,
                None,
                g["bearing_deg"],
                hypot(g["east_mps"], g["north_mps"]),
            )
            ref, s = reversal(a, m, b)
            est, t = reversal(a, pred, b)
            yield dict(
                day=run["day"],
                resort=run["resort"],
                run=run["run_number"],
                run_id=rid,
                seconds=[r["time_s"] - start for r in w],
                bearings=[r["bearing_deg"] for r in w],
                estimated=pred[4],
                risk=g["heading_risk_deg"],
                ref=ref,
                est=est,
                strength=s,
                pred_strength=t,
            )


if __name__ == "__main__":
    from experiments.probability.infer import Predictor, torch

    torch.set_num_threads(1)
    with connect(FROZEN) as db:
        rows = list(masks(db, Predictor()))
    folder = TURNS / "v1"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "midpoints.json").write_text(json.dumps(rows, allow_nan=False))
    print(Counter((r["ref"], r["est"]) for r in rows))
