"""Replay identical validation windows from the original context spacing diagnostic."""

from ..context.train import datasets
from .evaluate import load, OUT, base, torch, json

torch.set_num_threads(1)
ck, predict = load(OUT / "mixed.pt")


def dense(r):
    f = r["features"]
    return all(abs(f[6 * k + j] - k) < 0.05 for k in range(1, 5) for j in (0, 3))


rows = [r for r in datasets()[0]["validation"] if dense(r)]
assert len(rows) == 2410
result = {}
for stride in [1, 2]:
    features = []
    for row in rows:
        f = row["features"]
        features.append(f[:6] + f[6 * stride : 6 * stride + 6] + [0.5])
    x = torch.tensor(features, dtype=torch.float64)
    b = torch.tensor([r["baseline"] for r in rows], dtype=torch.float64)
    y = b + torch.tensor([r["residual"] for r in rows], dtype=torch.float64)
    d = {}
    for name, fn in [
        ("mixed", predict),
        ("endpoint", load(base.ROOT / "context/k0_residual.pt")[1]),
        ("old", load(base.ROOT / "context/k1_residual.pt")[1]),
    ]:
        d[name] = base.metrics(fn(x, b), y, ck["scales"])
    print(stride, [(k, v["loss"]) for k, v in d.items()])
    result[stride] = d
print(
    ck["epoch"],
    len(ck["history"]),
    sum(ck["counts"]),
    sum(k[1] * v - v for k, v in zip(ck["patterns"], ck["counts"])),
)
(OUT / "matched.json").write_text(json.dumps(result, indent=2))
