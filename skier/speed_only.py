"""Matched two-second position forecasts using speed as the only input."""

import csv
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN

from .forecast import OUT, measured_path

DEST = OUT / "speed"
SEED = 2028
EPOCHS = 100
BATCH = 256
LR = 0.01


def local_path(displacements, bearing):
    # East + i*north rotated to forward + i*left.
    return displacements * np.exp(1j * np.radians(bearing - 90))


def examples(db, split):
    rows = []
    for run in db.execute(
        "SELECT * FROM runs WHERE source='slopes' AND split=? ORDER BY run_id", (split,)
    ):
        for w in quality_windows(db, run["run_id"], size=12):
            path = measured_path(w)
            if path is None:
                continue
            t, d = path
            now = w[1]
            target = local_path(d[1], now["bearing_deg"])
            rows.append(
                {
                    "day": run["day"],
                    "run": run["run_number"],
                    "seq": now["seq"],
                    "speed": now["speed_mps"],
                    "dt": t[1],
                    "forward": target.real,
                    "left": target.imag,
                }
            )
    return rows


def network(width=1):
    return nn.Sequential(nn.Linear(width, 8), nn.ReLU(), nn.Linear(8, 2))


def metrics(pred, y):
    distance = torch.linalg.vector_norm(pred - y, dim=1)
    return torch.stack(
        [
            distance.mean(),
            *torch.quantile(distance, torch.tensor([0.5, 0.9], device=y.device)),
        ]
    )


def write(name, rows, folder=DEST):
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train():
    DEST.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if device == "cuda" else device)
    torch.manual_seed(SEED)
    with connect(FROZEN) as db:
        data = {split: examples(db, split) for split in ["train", "validation"]}
    inputs = {
        s: torch.tensor(
            [[r["speed"]] for r in rows], dtype=torch.float32, device=device
        )
        for s, rows in data.items()
    }
    targets = {
        s: torch.tensor(
            [[r["forward"], r["left"]] for r in rows],
            dtype=torch.float32,
            device=device,
        )
        for s, rows in data.items()
    }
    initial = network().to(device)
    x = inputs["train"]
    permutations = [torch.randperm(len(x), device=device) for _ in range(EPOCHS)]
    history = []

    @torch.no_grad()
    def record(name, epoch, split, pred):
        values = metrics(pred, targets[split]).tolist()
        row = {
            "model": name,
            "epoch": epoch,
            "split": split,
            "n": len(pred),
            "mean_m": values[0],
            "median_m": values[1],
            "p90_m": values[2],
        }
        history.append(row)
        if epoch in (0, EPOCHS):
            print(row, flush=True)
            key = "initial" if epoch == 0 and name != "straight" else name
            for r, (forward, left) in zip(data[split], pred.tolist()):
                r[key + "_forward"] = forward
                r[key + "_left"] = left

    for s, v in inputs.items():
        record("straight", 0, s, torch.cat([2 * v, torch.zeros_like(v)], dim=1))
    for name, objective in [("mse", nn.MSELoss()), ("mae", nn.L1Loss())]:
        model = deepcopy(initial)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        for epoch in range(EPOCHS + 1):
            if epoch:
                for idx in permutations[epoch - 1].split(BATCH):
                    opt.zero_grad()
                    loss = objective(model(x[idx]), targets["train"][idx])
                    loss.backward()
                    opt.step()
            for s, v in inputs.items():
                with torch.no_grad():
                    record(name, epoch, s, model(v))
        torch.save(model.cpu().state_dict(), DEST / f"{name}.pt")
    write("history.csv", history)
    for s, rows in data.items():
        write(s + ".csv", rows)


if __name__ == "__main__":
    train()
