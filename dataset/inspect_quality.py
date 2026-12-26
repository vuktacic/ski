"""Render representative quality decisions, using an in-memory preview before freeze."""

from .quality import OUT, FROZEN, annotate
from .loader import connect
from reconstruct import displacement
import sqlite3


def render(db):
    svg = [
        '<!doctype html><style>body{background:#101a24;color:white;font:14px system-ui}svg{width:100%}text{fill:#cbe0ee;font:13px system-ui}</style><b>Quality review · 20 seconds around each example</b><svg viewBox="0 0 680 399">'
    ]
    for k, (title, query) in enumerate(
        [
            ("Velocity mismatch", "day='2024-03-24' and run_number=10 and seq=149"),
            ("High uncertainty", "reasons='uncertain'"),
            (
                "Possible ascent",
                "eligible=1 and reasons='ascent_review' and source='slopes'",
            ),
            (
                "Retained bend",
                "eligible=1 and observed=0 and heading_risk_deg between 7 and 8",
            ),
        ]
    ):
        row = db.execute(
            "select * from assessed join runs using(run_id) where "
            + query
            + " order by day,seq limit 1"
        ).fetchone()
        rid = row["run_id"]
        t = row["time_s"]
        rows = list(
            db.execute(
                "select * from assessed where run_id=? and time_s between ? and ? order by seq",
                (rid, t - 10, t + 10),
            )
        )
        offset = 90 * (k + 1)
        svg.append(
            f'<text x="4" y="{offset - 54}">{title}</text><text x="4" y="{offset - 31}">{row["day"]} · Run {row["run_number"]}</text><text x="4" y="{offset - 10}">{row["reasons"] or "Accepted"}</text>'
        )
        xyz = [
            displacement((0, row["lat"], row["lon"]), (0, p["lat"], p["lon"]))
            for p in rows
        ]
        scale = 70 / max(1, max(map(abs, xyz)))
        for p, u in zip(rows, xyz):
            x = 490 + (p["time_s"] - t) * 9
            y = offset - p["speed_mps"] * 3
            c = "#ff9566" if not p["eligible"] else "#4cd7be"
            for a, b in [
                (x, y),
                (340 + u.real * scale / 2, offset - 37 - u.imag * scale / 2),
            ]:
                svg.append(
                    f'<circle cx="{a}" cy="{b}" r="3" fill="{c}" stroke="{"white" if p["seq"] == row["seq"] else "none"}"/>'
                )
    svg.append(
        '<text x="310" y="387">Path</text><text x="438" y="387">Speed over time</text></svg><br>Teal = retained · Orange = excluded · White ring = selected'
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "examples.html").write_text("".join(svg))


if __name__ == "__main__":
    if FROZEN.exists():
        with connect(FROZEN) as db:
            render(db)
    else:
        d = sqlite3.connect(":memory:")
        with connect() as db:
            db.backup(d)
        annotate(d)
        render(d)
