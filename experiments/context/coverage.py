"""python -m experiments.context.coverage"""

from features import ROOT, flags
from reconstruct import archives, runs, windows
from audit import ZipFile, BytesIO, ElementTree
from itertools import pairwise
from collections import Counter
import json


def eligible(points, i, j, k):
    if i < k or j + k >= len(points):
        return False
    clip = points[i - k : j + k + 1]
    return (
        all(5 <= p[5] <= 45 and 0 <= p[4] < 360 for p in clip)
        and all(0.8 <= b[0] - a[0] <= 2.2 for a, b in pairwise(clip))
        and not flags(clip)
    )


split = json.loads((ROOT / "split.json").read_text())
counts = Counter()
for path in archives():
    with ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".slopes"):
                continue
            with ZipFile(BytesIO(z.read(name))) as activity:
                meta = ElementTree.fromstring(activity.read("Metadata.xml"))
                part = split[meta.get("start")[:10]]
                if part == "test":
                    continue
                gps = [
                    tuple(map(float, line.split(b",")))
                    for line in activity.read("GPS.csv").splitlines()
                ]
            for _, points in runs(meta, gps):
                for i, _ in windows(points, 2):
                    for k in range(5):
                        if not eligible(points, i, i + 2, k):
                            break
                        counts[part, "masked", k] += 1
                        if (
                            k
                            and min(
                                points[i][0] - points[i - 1][0],
                                points[i + 3][0] - points[i + 2][0],
                            )
                            > 1.5
                        ):
                            counts[part, "masked2", k] += 1
                for i, (a, b) in enumerate(pairwise(points)):
                    if 1.8 <= b[0] - a[0] <= 2.2:
                        for k in range(5):
                            if not eligible(points, i, i + 1, k):
                                break
                            counts[part, "real", k] += 1
                            if abs(b[0] - a[0] - 2) > 0.003:
                                counts[part, "jitter", k] += 1
                            if (
                                k
                                and min(
                                    a[0] - points[i - 1][0], points[i + 2][0] - b[0]
                                )
                                > 1.5
                            ):
                                counts[part, "both2", k] += 1
for part in ("train", "validation"):
    for kind in ("masked", "real", "jitter", "both2", "masked2"):
        print(part, kind, [counts[part, kind, k] for k in range(5)])
