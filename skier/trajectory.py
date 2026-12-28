"""Compare equal and near-term weighted losses for four future positions."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataset.loader import connect
from dataset.quality import FROZEN

from .forecast import MODELS, OUT, forecast
from .history import features, windows
from .speed_only import BATCH, EPOCHS, LR, SEED, local_path, metrics, write

DEST = OUT / "trajectory"
WEIGHTS = {"equal": [1, 1, 1, 1], "early": [4, 3, 2, 1]}


def network():
    return nn.Sequential(
        nn.Linear(10, 8), nn.ReLU(), nn.Linear(8, 8), nn.Unflatten(1, (4, 2))
    )


def weighted_loss(pred, target, weights):
    per_time = (pred - target).square().mean(dim=(0, 2))
    return (per_time * weights).sum() / weights.sum()


def dataset(db, split, device):
    ids, inputs, paths = [], [], []
    for run, w, d in windows(db, split):
        now = w[4]
        ids.append({"day": run["day"], "run": run["run_number"], "seq": now["seq"]})
        inputs.append(features(w[:5]))
        base = forecast(w[3], now, np.arange(1, 5))
        paths.append(local_path(np.vstack([d[:4], base]), now["bearing_deg"]))
    z = np.stack(paths)
    x = torch.as_tensor(np.stack(inputs), device=device, dtype=torch.float32)
    y = torch.as_tensor(
        np.stack([z.real, z.imag], axis=-1), device=device, dtype=torch.float32
    )
    return ids, x, y


def train():
    DEST.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if device == "cuda" else device)
    torch.manual_seed(SEED)
    with connect(FROZEN) as db:
        data = {s: dataset(db, s, device) for s in ["train", "validation"]}
    _, x, paths = data["train"]
    initial = network().to(device)
    orders = [torch.randperm(len(x), device=device) for _ in range(EPOCHS)]
    scores = []
    predictions = {}

    def score(split, name, pred):
        ids, _, p = data[split]
        for h in range(4):
            mean, median, p90 = metrics(pred[:, h], p[:, 0, h]).tolist()
            scores.append(
                {
                    "split": split,
                    "model": name,
                    "seconds": h + 1,
                    "n": len(ids),
                    "mean_m": mean,
                    "median_m": median,
                    "p90_m": p90,
                }
            )
        if split == "validation":
            predictions[name] = pred.cpu().numpy()
            print(name, [round(r["median_m"], 3) for r in scores[-4:]], flush=True)

    for s, (_, _, p) in data.items():
        for i, name in enumerate(MODELS, 1):
            score(s, name, p[:, i])
    for name, values in WEIGHTS.items():
        model = deepcopy(initial)
        weights = torch.tensor(values, device=device, dtype=torch.float32)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        for order in orders:
            for idx in order.split(BATCH):
                opt.zero_grad()
                loss = weighted_loss(model(x[idx]), paths[idx, 0], weights)
                loss.backward()
                opt.step()
        with torch.no_grad():
            for s, (_, v, _) in data.items():
                score(s, name, model(v))
        torch.save(model.cpu().state_dict(), DEST / f"{name}.pt")
    write("scores.csv", scores, DEST)
    ids, _, p = data["validation"]
    predictions["gps"] = p[:, 0].cpu().numpy()
    rows = []
    for i, key in enumerate(ids):
        for h in range(4):
            row = dict(**key, seconds=h + 1)
            for name, pts in predictions.items():
                row[name + "_forward"], row[name + "_left"] = pts[i, h]
            rows.append(row)
    write("paths.csv", rows, DEST)
    examples = []
    for i, r in enumerate(ids):
        label = f"{r['day']} · Run {r['run']} · #{r['seq']}"
        examples.append(
            [
                label,
                {
                    k: p[i].astype(float).round(3).tolist()
                    for k, p in predictions.items()
                },
            ]
        )
    # Revisit the two previously examined turns first.
    selected = ["2026-03-14 · Run 5 · #112", "2026-03-14 · Run 4 · #861"]
    examples.sort(key=lambda a: selected.index(a[0]) if a[0] in selected else 2)
    data_json = json.dumps(
        [[r for r in scores if r["split"] == "validation"], examples],
        separators=(",", ":"),
        allow_nan=False,
    )
    (DEST / "review.html").write_text(
        Path(__file__).with_suffix(".in").read_text().replace("__DATA__", data_json)
    )


if __name__ == "__main__":
    train()
