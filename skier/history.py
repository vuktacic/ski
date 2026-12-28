"""Test whether four seconds of measured velocity history help at two seconds."""

import argparse
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN

from .forecast import OUT, forecast, measured_path
from .speed_only import BATCH, EPOCHS, LR, SEED, local_path, metrics, network, write

DEST = OUT / "history"


def features(past):
    """Five (forward, left) pairs in chronological order, relative to current bearing."""
    bearing = past[-1]["bearing_deg"]
    v = [
        f["speed_mps"] * np.exp(1j * np.radians(bearing - f["bearing_deg"]))
        for f in past
    ]
    return np.column_stack((np.real(v), np.imag(v))).ravel()


def windows(db, split):
    """Shared cohort for two-second and multi-horizon predictions."""
    for run in db.execute(
        "SELECT * FROM runs WHERE source='slopes' AND split=? ORDER BY run_id", (split,)
    ):
        for w in quality_windows(db, run["run_id"], size=15):
            path = measured_path(w[3:])
            if path is None:
                continue
            _t, d = path
            now = w[4]
            if any(
                abs(now["time_s"] - f["time_s"] - (4 - i)) > 0.1
                for i, f in enumerate(w[:4])
            ):
                continue
            yield run, w, d


def examples(db, split):
    rows = []
    for run, w, d in windows(db, split):
        now = w[4]
        bearing = now["bearing_deg"]
        target = local_path(d[1], bearing)
        arc = local_path(forecast(w[3], now, [2.0])[1, 0], bearing)
        row = {
            "day": run["day"],
            "run": run["run_number"],
            "seq": now["seq"],
            "speed": now["speed_mps"],
            "forward": target.real,
            "left": target.imag,
            "straight_forward": 2 * now["speed_mps"],
            "straight_left": 0.0,
            "arc_forward": arc.real,
            "arc_left": arc.imag,
        }
        row.update({f"x{i}": v for i, v in enumerate(features(w[:5]))})
        rows.append(row)
    return rows


def initial_pair(zero_history=False):
    # Optional control reproduces the collapsed run with identical initial predictions.
    speed = network()
    history = network(10)
    if not zero_history:
        return speed, history
    with torch.no_grad():
        history[0].weight.zero_()
        history[0].weight[:, 8:9].copy_(speed[0].weight)
        history[0].bias.copy_(speed[0].bias)
        history[2] = deepcopy(speed[2])
    return speed, history


def train(zero_history=False):
    folder = OUT / "history_zero" if zero_history else DEST
    folder.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if device == "cuda" else device)
    torch.manual_seed(SEED)
    with connect(FROZEN) as db:
        data = {s: examples(db, s) for s in ["train", "validation"]}

    def tensor(s, keys):
        return torch.tensor(
            [[r[k] for k in keys] for r in data[s]], device=device, dtype=torch.float32
        )

    x = {s: tensor(s, [f"x{i}" for i in range(10)]) for s in data}
    y = {s: tensor(s, ["forward", "left"]) for s in data}
    orders = [torch.randperm(len(x["train"]), device=device) for _ in range(EPOCHS)]
    scores = []

    def score(s, name, epoch, pred):
        mean, median, p90 = metrics(pred, y[s]).tolist()
        row = {
            "split": s,
            "model": name,
            "epoch": epoch,
            "n": len(pred),
            "mean_m": mean,
            "median_m": median,
            "p90_m": p90,
        }
        scores.append(row)
        if epoch == EPOCHS or epoch is None:
            print(row, flush=True)
            for r, (forward, left) in zip(data[s], pred.tolist()):
                r[name + "_forward"] = forward
                r[name + "_left"] = left

    for s in data:
        for name in ["straight", "arc"]:
            score(s, name, None, tensor(s, [name + "_forward", name + "_left"]))
    for name, model in zip(["speed", "history"], initial_pair(zero_history)):
        model.to(device)
        inputs = {s: v[:, 8:9] if name == "speed" else v for s, v in x.items()}
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        objective = nn.MSELoss()
        for epoch in range(EPOCHS + 1):
            if epoch:
                for idx in orders[epoch - 1].split(BATCH):
                    opt.zero_grad()
                    loss = objective(model(inputs["train"][idx]), y["train"][idx])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                for s, v in inputs.items():
                    score(s, name, epoch, model(v))
        torch.save(model.cpu().state_dict(), folder / f"{name}.pt")
    write("scores.csv", scores, folder)
    for s, rows in data.items():
        write(s + ".csv", rows, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero-history", action="store_true")
    train(**vars(parser.parse_args()))
