"""Paired supervised comparison using the available Cypress winters."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from signals.style import winter

from .corridors import measured_starts
from .free import ROOT, SEED, Site, examples, network, starts, trial

TRAIN = {"2024-01-09", "2024-03-17", "2024-12-23", "2024-12-27", "2025-01-01"}
VALIDATION = {"2025-01-11", "2025-01-18"}


def section_metrics(time, velocity):
    heading = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    speed = np.linalg.norm(velocity, axis=1)
    return [
        [
            speed[i : i + 5].mean(),
            np.degrees(abs(np.diff(heading[i : i + 5])).sum())
            / (time[i + 4] - time[i]),
            speed[i + 4] - speed[i],
        ]
        for i in range(0, len(speed) - 4, 4)
    ]


def style_comparison(folder, results):
    samples = {name: [] for name in ("recorded", *results)}
    for day, number, _, gps in measured_starts():
        key = f"{day}-{number}"
        if not all("flags" in model["runs"].get(key, {}) for model in results.values()):
            continue
        samples["recorded"].extend(section_metrics(gps[:, 0], gps[:, 3:5]))
        for name in results:
            run = json.loads((folder / f"{name}-{key}.json").read_text())
            frames = np.array(run["frames"])[:401:20]
            samples[name].extend(section_metrics(frames[:, 0], frames[:, 4:6]))
    return {
        "sections": len(samples["recorded"]),
        "medians": {
            name: np.median(rows, axis=0).tolist() if rows else None
            for name, rows in samples.items()
        },
    }


def fit(x, y, speed, early, validation, old_weight, seed=SEED):
    device = x.device
    torch.manual_seed(seed)
    model = network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    weights = torch.where(early, old_weight, 1.0)
    for _ in range(45):
        for idx in torch.randperm(len(x), device=device).split(128):
            pred = model(x[idx])
            loss = F.cross_entropy(pred[:, :-1], y[idx], reduction="none")
            loss = loss + (pred[:, -1] - speed[idx]).square()
            optimizer.zero_grad()
            ((loss * weights[idx]).mean() / weights.mean()).backward()
            optimizer.step()
    model.cpu().eval()
    with torch.no_grad():
        vx, vy, vs = validation
        pred = model(vx)
        score = {
            "angle_nll": F.cross_entropy(pred[:, :-1], vy).item(),
            "speed_mae_mps": 4 * (pred[:, -1] - vs).abs().mean().item(),
        }
    return model, score


def main():
    folder = ROOT / "recent"
    folder.mkdir(parents=True, exist_ok=True)
    site = Site()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, speed, days = examples(site, TRAIN, include_dates=True)
    validation = examples(site, VALIDATION)
    x, y, speed = (v.to(device) for v in (x, y, speed))
    early = torch.tensor([winter(day) == 2024 for day in days], device=device)
    print(device, len(x), int(early.sum()), len(validation[0]), flush=True)
    results = {}
    for name, old_weight in (("uniform", 1.0), ("recent", 0.25)):
        model, score = fit(x, y, speed, early, validation, old_weight)
        torch.save(model.state_dict(), folder / f"{name}.pt")
        results[name] = {"validation": score, "runs": {}}
        print(name, score, flush=True)
        for key, start in starts():
            if key[:10] in VALIDATION:
                try:
                    run = trial(site, model, start, SEED)
                except ValueError as exc:
                    if str(exc) != "Stopped":
                        raise
                    results[name]["runs"][key] = {"stopped": True}
                    continue
                results[name]["runs"][key] = run["metrics"]
                (folder / f"{name}-{key}.json").write_text(
                    json.dumps(run, allow_nan=False)
                )
        (folder / "scores.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )

    style = style_comparison(folder, results)
    (folder / "style.json").write_text(json.dumps(style, indent=2))


if __name__ == "__main__":
    main()
