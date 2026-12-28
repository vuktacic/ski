"""B and C. Matched capacity experiments and a separate Cypress slope ablation."""

import argparse
import json

import numpy as np
import torch
from torch import nn

from dataset.loader import connect
from dataset.quality import FROZEN

from .closed_loop import DEST as LOOP
from .closed_loop import rollout
from .forecast import OUT
from .speed_only import BATCH, EPOCHS, LR, SEED, metrics, write
from .trajectory import WEIGHTS, dataset, weighted_loss

DEST = OUT / "improve"
SIZES = {"8": [8], "32": [32], "64x2": [64, 64], "128x2": [128, 128]}


def net(widths, terrain=False):
    layers = []
    n = 10
    for width in widths:
        layers.extend([nn.Linear(n, width), nn.ReLU()])
        n = width
    model = nn.Sequential(*layers, nn.Linear(n, 8), nn.Unflatten(1, (4, 2)))
    if terrain:
        # Same starting function, two extra trainable columns.
        layer = nn.Linear(12, widths[0])
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:, :10].copy_(model[0].weight)
            layer.bias.copy_(model[0].bias)
        model[0] = layer
    return model


def fit(data, name, widths, seed, device, terrain=False):
    torch.manual_seed(seed)
    model = net(widths, terrain).to(device)
    x, y = data["train"]
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    weights = torch.tensor(WEIGHTS["early"], dtype=torch.float32, device=device)
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x), device=device, generator=rng).split(BATCH):
            opt.zero_grad()
            loss = weighted_loss(model(x[idx]), y[idx], weights)
            loss.backward()
            opt.step()
    model.eval()
    scores = []
    with torch.no_grad():
        for split, (v, t) in data.items():
            pred = model(v)
            errors = torch.linalg.vector_norm(pred - t, dim=-1)
            row = {
                "name": name,
                "seed": seed,
                "parameters": sum(p.numel() for p in model.parameters()),
                "split": split,
                "n": len(v),
                "mean_m": errors.mean().item(),
            }
            for h in range(4):
                row[f"median_{h + 1}s"] = metrics(pred[:, h], t[:, h])[1].item()
            scores.append(row)
            print(
                name,
                seed,
                split,
                len(v),
                np.round(list(row.values())[5:], 3),
                flush=True,
            )
    torch.save(model.cpu().state_dict(), DEST / f"{name}-{seed}.pt")
    return model, scores


def capacity(device):
    with connect(FROZEN) as db:
        data = {}
        for s in ["train", "validation"]:
            _, x, y = dataset(db, s, device)
            data[s] = (x, y[:, 0])
    runs = json.loads((LOOP / "runs.json").read_text())
    scores = []
    rollouts = {}
    for name, widths in SIZES.items():
        model, rows = fit(data, name, widths, SEED, device)
        scores.extend(rows)
        rollouts[name] = {}
        for n, r in runs.items():
            f, _, _ = rollout(model, np.array(r["seed"]))
            xy = f[::20, 1:3]
            error = np.linalg.norm(xy[1:] - np.array(r["gps"])[1:], axis=1)
            rollouts[name][n] = {"path": xy.tolist(), "errors": error.tolist()}
            print(name, n, error.mean(), error[-1], flush=True)
        write("capacity.csv", scores, DEST)
        (DEST / "rollouts.json").write_text(json.dumps(rollouts, allow_nan=False))


def gravity_features(normal, velocity):
    """Horizontal projection of slope-parallel gravity in the skier's heading frame."""
    f = velocity / np.linalg.norm(velocity)
    g = 9.81 * normal[2] * normal[:2]
    return [g @ f, g @ np.array([-f[1], f[0]])]


def cypress_data(device):
    from pyproj import Transformer

    from terrain import ORIGIN
    from terrain.surface import Terrain

    from .history import features, windows
    from .speed_only import local_path

    ground = Terrain.load(smooth=17)
    project = Transformer.from_crs(4326, 3157, always_xy=True)
    samples = {"train": [], "validation": []}
    with connect(FROZEN) as db:
        for r, w, d in windows(db, "train"):
            if r["resort"] != "Cypress Mountain":
                continue
            now = w[4]
            lon, lat = now["lon"], now["lat"]
            xy = np.array(project.transform(lon, lat))
            north = np.array(project.transform(lon, lat + 1e-5)) - xy
            az = np.radians(now["bearing_deg"]) + np.arctan2(*north)
            normal = ground.normal(*(xy - ORIGIN))
            if not np.isfinite(normal).all():
                continue
            g = gravity_features(normal, np.array([np.sin(az), np.cos(az)]))
            z = local_path(d[:4], now["bearing_deg"])
            split = "validation" if r["day"] >= "2025-01-01" else "train"
            samples[split].append(
                (np.r_[features(w[:5]), g], np.column_stack([z.real, z.imag]))
            )
    return {
        s: tuple(
            torch.as_tensor(np.stack(a), device=device, dtype=torch.float32)
            for a in zip(*rows)
        )
        for s, rows in samples.items()
    }


def terrain_test(device):
    data = cypress_data(device)
    scores = []
    for seed in [SEED, SEED + 1, SEED + 2]:
        for use in [False, True]:
            sample = {s: (x if use else x[:, :10], y) for s, (x, y) in data.items()}
            _, rows = fit(sample, "slope" if use else "motion", [32], seed, device, use)
            scores.extend(rows)
    write("terrain.csv", scores, DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["capacity", "terrain"])
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    experiment = capacity if args.experiment == "capacity" else terrain_test
    experiment("cuda" if torch.cuda.is_available() else "cpu")
