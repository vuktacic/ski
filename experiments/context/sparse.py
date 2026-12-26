"""Matched validation replay of consecutive 2 s sampling, without retraining."""

from .train import base, OUT, datasets
import torch

torch.set_num_threads(1)
val = datasets()[0]["validation"]


# Existing features contain elapsed time to each neighbor. Require all 4
# neighbors to be at 1s steps so taking every second fix emulates 2s recording.
def dense(r):
    f = r["features"]
    return all(abs(f[6 * k + j] - k) < 0.05 for k in range(1, 5) for j in (0, 3))


rows = [r for r in val if dense(r)]
print(len(rows))
for k in (0, 1, 2):
    ck = torch.load(OUT / f"k{k}_residual.pt", map_location="cpu", weights_only=True)
    net = base.mlp(len(ck["cols"]))
    net.load_state_dict(ck["state"])
    net.eval()
    for stride in (1, 2):
        # Remap raw inputs BEFORE applying the frozen column normalization.
        inputs = []
        for row in rows:
            f = row["features"]
            q = f.copy()
            for j in range(1, k + 1):
                q[6 * j : 6 * j + 6] = f[6 * j * stride : 6 * j * stride + 6]
            inputs.append(dict(row, features=q))
        x, b, r = base.tensors(inputs, ck["schema"])
        with torch.no_grad():
            p = net(x[:, ck["cols"]].float()) * ck["spread"] + ck["center"] + b.float()
        stats = base.metrics(p, b + r, ck["scales"])
        print(
            k,
            stride,
            stats["loss"],
            *[
                round(stats[q]["median"], 4)
                for q in ("position", "velocity", "speed", "heading")
            ],
        )
