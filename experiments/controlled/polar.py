"""Single controlled fit using cubic positions and polar velocities."""

from .train import base, data, OUT
from reconstruct import polar_velocity
import json
import torch

DEST = OUT / "polar"


def replace(rows, tensors):
    x, b, r = tensors
    updated = b.clone()
    assert len(rows) == len(b)
    velocities = []
    for row in rows:
        T, _, _, u, vx, vy = row["features"][:6]
        v = polar_velocity(u, complex(vx, vy), row["query_time"] / T)
        velocities.append([v.real, v.imag])
    updated[:, 2:] = torch.tensor(velocities, dtype=b.dtype)
    residual = b + r - updated
    torch.testing.assert_close(updated + residual, b + r)
    return x, updated, residual


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    original, schema, train, val, valid = data()
    scales = base.training_scales(train[2])
    assert scales.tolist() == original["scales"]
    rows = [
        json.loads(s) for s in (base.ROOT / "midpoints.jsonl").read_text().splitlines()
    ]
    tr = replace(rows, train)
    va = replace(valid, val)
    reference = base.metrics(va[1], val[1] + val[2], scales)
    replay = json.loads((base.ROOT / "first/polar.json").read_text())
    assert abs(reference["loss"] - replay["all"]["Polar"]["loss"]) < 1e-8
    DEST.mkdir(parents=True, exist_ok=True)
    assert not (DEST / "A_residual.pt").exists()
    base.OUT = DEST
    fit = base.fit(tr, va, schema, "A", "residual", scales)
    (DEST / "results.json").write_text(
        json.dumps(dict(baseline=reference, fit=fit), indent=2, allow_nan=False)
    )
    print("Completed polar residual", fit["epoch"], fit["seconds"])
