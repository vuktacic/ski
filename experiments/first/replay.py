from pathlib import Path

"""Run .venv/bin/python -m experiments.first.replay"""
from .train import OUT, ROOT, validation, tensors, metrics
from midpoint import mlp
from reconstruct import angle, polar_velocity
from itertools import groupby
from statistics import median
import json, torch

torch.set_num_threads(1)
ck = torch.load(OUT / "A_direct.pt", map_location="cpu", weights_only=True)
model = mlp(6)
model.load_state_dict(ck["state"])
model.eval()
rows, _ = validation(json.loads((ROOT / "split.json").read_text()))
x, b, res = tensors(rows, ck["schema"])
with torch.no_grad():
    pred = model(x[:, ck["cols"]].float()) * ck["spread"] + ck["center"]
truth = b + res
assert (
    abs(
        metrics(pred, truth, ck["scales"])["loss"]
        - json.loads((OUT / "results.json").read_text())["fits"]["A_direct"]["loss"]
    )
    < 1e-5
)

polar = b.clone()
turn = []
for i, row in enumerate(rows):
    T, _, _, u, vx, vy = row["features"][:6]
    v = complex(vx, vy)
    turn.append(angle(u, v))
    w = polar_velocity(u, v, row["query_time"] / T)
    polar[i, 2:] = torch.tensor([w.real, w.imag], dtype=torch.float64)


def xy(z):
    return [round(z.real, 5), round(z.imag, 5)]


def replay(ids):
    # Join consecutive endpoint chords in a local frame using the recorded end bearings.
    first = rows[ids[0]]
    origin = 0j
    rot = 1 + 0j
    time = 0
    fixes = [[0, 0]]
    gaps = []
    for i in ids:
        T, dx, dy, u, vx, vy = rows[i]["features"][:6]
        points = []
        for tensor in [truth, b, pred, polar]:
            a, c, d, e = tensor[i].tolist()
            points.append(xy(origin + rot * complex(a, c)) + xy(rot * complex(d, e)))
        gaps.append([round(time + rows[i]["query_time"], 3), points])
        time += T
        origin += rot * complex(dx, dy)
        rot *= complex(vx, vy) / abs(complex(vx, vy))
        fixes.append(xy(origin))
    return dict(day=first["day"], run=first["run"] + 1, fixes=fixes, gaps=gaps)


clips = []
for day, group in groupby(range(len(rows)), key=lambda i: rows[i]["day"]):
    stretches = [
        list(g)
        for _, g in groupby(
            group,
            key=lambda i: (rows[i]["session"], rows[i]["run"], rows[i]["index"] - i),
        )
    ]
    ids = max(stretches, key=len)[::2]
    clip = replay(ids)
    print(day, clip["run"], len(ids), clip["fixes"][-1])
    clips.append(clip)
summary = {}
groups = {
    "all": range(len(rows)),
    "<10": [i for i, t in enumerate(turn) if t < 10],
    "10–30": [i for i, t in enumerate(turn) if 10 <= t < 30],
    "≥30": [i for i, t in enumerate(turn) if t >= 30],
}
for label, ids in groups.items():
    ids = list(ids)
    print(label, len(ids))
    summary[label] = {"count": len(ids)}
    for name, a in [("Cartesian", b), ("Polar", polar), ("Network", pred)]:
        m = metrics(a[ids], truth[ids], ck["scales"])
        m["signed_speed_median"] = (
            (a[ids, 2:].norm(dim=1) - truth[ids, 2:].norm(dim=1)).quantile(0.5).item()
        )
        summary[label][name] = m
        print(
            name,
            *[round(m[k]["median"], 4) for k in ["speed", "heading", "velocity"]],
            round(m["loss"], 4),
            round(m["signed_speed_median"], 4),
        )
(OUT / "polar.json").write_text(json.dumps(summary, indent=2))
template = Path(__file__).with_name("replay.in")
if template.exists():
    (OUT / "replay.html").write_text(
        template.read_text().replace("__CLIPS__", json.dumps(clips))
    )
