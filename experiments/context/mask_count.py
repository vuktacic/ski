"""python -m experiments.context.mask_count"""

from collections import Counter
import json
from audit import ZipFile, BytesIO, ElementTree, runs
from features import ROOT, flags
from reconstruct import archives, windows
from sensor_audit import recordings


def count(points):
    return sum(
        not flags(w) and all(1.8 <= w[j + 2][0] - w[j][0] <= 2.2 for j in (0, 2, 4))
        for _, w in windows(points, 6)
    )


totals = Counter()
split = json.loads((ROOT / "split.json").read_text())
for path in archives():
    with ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".slopes"):
                continue
            with ZipFile(BytesIO(z.read(name))) as act:
                m = ElementTree.fromstring(act.read("Metadata.xml"))
                part = split[m.get("start")[:10]]
                if part == "test":
                    continue
                gps = [
                    tuple(map(float, line.split(b",")))
                    for line in act.read("GPS.csv").splitlines()
                ]
            totals[part] += sum(count(p) for _, p in runs(m, gps))
for i, (_, s) in enumerate(recordings(), 1):
    n = count(
        [
            tuple(
                p[k]
                for k in [
                    "seconds_elapsed",
                    "latitude",
                    "longitude",
                    "altitude",
                    "bearing",
                    "speed",
                ]
            )
            for p in s["LocationGps"]
        ]
    )
    print(i, n)
    totals["phone"] += n
print(totals)
