from local_paths import ANNOTATIONS, SIGNALS
import json, re

root = SIGNALS
root.mkdir(parents=True, exist_ok=True)
d = json.loads(re.search("const data=(.*)", (root / "fresh.html").read_text())[1])
from sensor_audit import recordings
from itertools import islice

marks = json.loads((ANNOTATIONS / "run3-transitions.json").read_text())["rounded_seconds"]
_, streams = next(islice(recordings(), 2, None))
angles = {round(p["seconds_elapsed"]): p["bearing"] for p in streams["LocationGps"]}
bearing = [angles[t] for t in range(72, 93)]


def line(points, color, width):
    return f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="{width}"/>'


def x(t):
    return 42 + t * 30


h = """<!doctype html><style>body{margin:0;font:14px system-ui}svg{width:100%;display:block}text{fill:currentColor;font:13px system-ui}</style><b>Run 3</b>　<span style="color:#db903c">┃ Your picks</span>　<span style="color:#a58be0">┊ GPS reversals</span><svg viewBox="0 0 665 302"><text x="42" y="17">GPS bearing (°)</text><text x="42" y="164">Phone Z · 1 s average, centered (m/s²)</text>"""
for y, v in [(32, 160), (80, 80), (128, 0), (188, 1), (225, 0), (262, -1)]:
    h += f'<text x="5" y="{y + 4}">{v}</text>' + line(
        [(42, y), (642, y)], "#8b9aaa66", 1
    )
for t in range(0, 21, 2):
    h += f'<text x="{x(t) - 10}" y="297">{72 + t}s</text>'
for a, b in [(26, 133), (172, 278)]:
    for t in marks:
        h += line([(x(t - 72), a), (x(t - 72), b)], "#db903c", 1.6)
    for t in d["gps"]:
        h += line([(x(t), a), (x(t), b)], "#a58be0", 2).replace(
            "/>", ' stroke-dasharray="4 3"/>'
        )
h += line([(x(i), 128 - 0.6 * v) for i, v in enumerate(bearing)], "#149e99", 2.5)
h += line([(x(t), 225 - 37 * v) for t, v in zip(d["t"], d["z"][1])], "#149e99", 1.5)
(root / "run3-review.html").write_text(h + "</svg>")
