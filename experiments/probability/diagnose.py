"""Weighted error correlations for five deterministic models on validation only."""

from ..grid.verify import predict
from ..grid.train import OUT, torch, tracks, examples, save
import csv


def correlations(e, w):
    w = w / w.sum()
    z = e - (e * w[:, None]).sum(0)
    cov = z.T @ (z * w[:, None])
    s = cov.diag().sqrt()
    return (cov / s[:, None] / s).tolist()


def main():
    torch.set_num_threads(1)
    with (OUT / "runs.csv").open() as f:
        top = sorted(
            (r for r in csv.DictReader(f) if r["seed"] == "2026"),
            key=lambda r: float(r["loss"]),
        )[:5]

    def load(name):
        return torch.load(OUT / (name + ".pt"), weights_only=True, map_location="cpu")

    ref = load(top[0]["name"])
    runs = list(tracks("validation"))
    rows, w, patterns = [], [], []
    for k, n in zip(ref["patterns"], ref["counts"]):
        block = [
            row
            for _, p in runs
            for row in examples(p, k, terrain=True, include_rotation=True)
        ]
        rows.extend(block)
        patterns.extend([k] * len(block))
        w.extend([n * (k[1] - 1) / len(block)] * len(block))
    x, b, r, rot = zip(*rows)
    x, b, r, w = [torch.tensor(z, dtype=torch.double) for z in (x, b, r, w)]
    rot = torch.tensor(rot, dtype=torch.cdouble)
    angle = torch.atan2(x[:, 5], x[:, 4]).rad2deg()
    groups = {
        "all": w > 0,
        "under10": angle.abs() < 10,
        "10to30": (angle.abs() >= 10) & (angle.abs() < 30),
        "left30": angle >= 30,
        "right30": angle <= -30,
    }
    for k in ref["patterns"]:
        groups["".join(map(str, k))] = torch.tensor([p == k for p in patterns])
    assert sum(int(v.sum()) for v in list(groups.values())[5:]) == len(w)
    result = {}
    for row in top:
        name = row["name"]
        e = b + r - predict(load(name), x, b)
        assert (
            abs(
                float((((e / ref["scales"]) ** 2).sum(1) * w).sum() / w.sum() / 2)
                - float(row["loss"])
            )
            < 1e-5
        )
        world = torch.view_as_real(
            torch.view_as_complex(e.reshape(-1, 2, 2)) * rot.conj()[:, None]
        ).reshape(-1, 4)
        result[name] = {
            k: dict(
                n=int(g.sum()),
                local=correlations(e[g], w[g]),
                global_EN=correlations(world[g], w[g]),
            )
            for k, g in groups.items()
        }
        print(
            name,
            [
                (k, round(m["local"][2][3], 3), round(m["global_EN"][2][3], 3))
                for k, m in list(result[name].items())[:5]
            ],
        )
    (OUT.parent / "probability").mkdir(exist_ok=True)
    save(OUT.parent / "probability/correlations.json", result)


if __name__ == "__main__":
    main()
