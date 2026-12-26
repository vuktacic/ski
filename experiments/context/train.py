"""Matched 5x2 comparison. Run .venv/bin/python -m experiments.context.train"""

from ..first import train as base
from features import CORE, CONTEXT
from reconstruct import velocity
import json, torch
from pathlib import Path
from statistics import mean, pstdev, median

OUT = Path("internal-docs/reconstruction/context")
K = 4


def extended(points, i):
    a, b = points[i], points[i + 2]
    row = base.make_row(points, i)
    if not row or base.flags(points[i - 1 : i + 4]):
        return
    rot = velocity(a).conjugate() / row["features"][3]
    features = row["features"][:6]
    for k in range(1, K + 1):
        if i < k or i + 2 + k >= len(points):
            return
        p, n = points[i - k], points[i + 2 + k]
        for point, near, endpoint in [
            (p, points[i - k + 1], a),
            (n, points[i + 1 + k], b),
        ]:
            if not (
                0.8 <= abs(point[0] - near[0]) <= 2.2
                and 5 <= point[5] <= 45
                and 0 <= point[4] < 360
            ):
                return
            if abs(point[3] - near[3]) > 20 * abs(point[0] - near[0]):
                return
            v = velocity(point) * rot
            features.extend([abs(point[0] - endpoint[0]), v.real, v.imag])
    assert features[6:12] == row["features"][8:]
    row["features"] = features
    return row


def datasets():
    split = json.loads((base.ROOT / "split.json").read_text())
    sets = {"train": [], "validation": []}
    for path in base.archives():
        with base.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith(".slopes"):
                    continue
                with base.ZipFile(base.BytesIO(z.read(name))) as activity:
                    meta = base.ElementTree.fromstring(activity.read("Metadata.xml"))
                    day = meta.get("start")[:10]
                    if split[day] == "test":
                        continue
                    gps = [
                        tuple(map(float, line.split(b",")))
                        for line in activity.read("GPS.csv").splitlines()
                    ]
                for run, (_, points) in enumerate(base.runs(meta, gps)):
                    for i, _ in base.windows(points, 2):
                        row = extended(points, i)
                        if row:
                            sets[split[day]].append(
                                dict(day=day, run=run, index=i, **row)
                            )
    cols = CORE + [f"{name}_{k}" for k in range(1, K + 1) for name in CONTEXT]
    vals = list(zip(*(row["features"] for row in sets["train"])))
    schema = dict(
        columns=cols,
        variants={f"k{k}": cols[: 6 + 6 * k] for k in range(K + 1)},
        mean=list(map(mean, vals)),
        std=[pstdev(c) or 1 for c in vals],
    )
    return sets, schema


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sets, schema = datasets()
    tr, va = [base.tensors(s, schema) for s in sets.values()]
    scales = torch.tensor(
        json.loads((base.ROOT / "first/results.json").read_text())["scales"],
        dtype=torch.float64,
    )
    base.OUT = OUT
    out = dict(
        counts={k: len(v) for k, v in sets.items()},
        seed=base.SEED,
        scales=scales.tolist(),
        fits={},
    )
    print(out, flush=True)
    for k in range(K + 1):
        for arm in ("direct", "residual"):
            key = f"k{k}_{arm}"
            if (OUT / (key + ".pt")).exists():
                raise FileExistsError(key)
            r = base.fit(tr, va, schema, f"k{k}", arm, scales)
            out["fits"][key] = r
            (OUT / "results.json").write_text(
                json.dumps(out, indent=2, allow_nan=False)
            )
            print(key, r["loss"], r["epoch"], flush=True)


if __name__ == "__main__":
    main()
