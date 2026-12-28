"""Run the four-point predictor on an open slope with causal velocity feedback."""

import json

import numpy as np
import torch

from dataset.loader import connect
from dataset.quality import FROZEN
from terrain.surface import Terrain

from .forecast import OUT
from .history import windows
from .skis import simulate
from .speed_only import local_path
from .trajectory import DEST as MODELS
from .trajectory import network

DEST = OUT / "loop"
SLOPE = np.radians(12)
STARTS = {5: 112, 4: 861}


def rotate(v, axis):
    c, s = axis / np.linalg.norm(axis)
    return np.asarray(v) @ np.array([[c, s], [-s, c]])


@torch.inference_mode()
def predict(model, v):
    # Express velocity in the current heading frame, then return world offsets.
    local = rotate(v, v[-1] * [1, -1])
    pred = model(torch.tensor(local.reshape(1, 10), dtype=torch.float32))[0].numpy()
    return rotate(pred, v[-1])


def commands(point, v, speed, p):
    # Pure pursuit through the 2 s point. Speed reference uses horizontal chord length.
    f, l = rotate(point, v * [1, -1])
    curvature = 2 * l / max(f * f + l * l, 1)
    target = np.hypot(f, l) / 2
    load = 9.81 * np.cos(SLOPE)
    free = (
        9.81 * np.tan(SLOPE) * v[0] / speed
        - p.glide * load
        - 0.5 * p.rho * p.cda * speed**2 / p.mass
    )
    brake = (free + (np.linalg.norm(v) - target) / 1.5) / (p.grip * load)
    return float(curvature), float(np.clip(brake, 0, 1))


class Feedback:
    def __init__(self, model, seed):
        self.model = model
        # Fill only the four seconds before launch at the controller cadence.
        self.samples = [
            np.interp(np.arange(-20, 0) / 5, np.arange(-4, 1), a) for a in seed.T
        ]
        self.samples = list(np.array(self.samples).T)
        self.plans = []

    def __call__(self, col, row, vx, vy, speed, p):
        v = np.array([vx, vy])
        if np.linalg.norm(v) < 0.1:
            raise ValueError("Stopped, no reliable heading")
        self.samples.append(v)
        recent = np.array(self.samples[-21::5])
        path = predict(self.model, recent)
        self.plans.append(path)
        return commands(path[1], v, speed, p)


def open_slope():
    x = np.arange(-250, 250) + 0.5
    return Terrain(np.tile(-np.tan(SLOPE) * x, (500, 1)), -250, 250)


def rollout(model, seed):
    ground = open_slope()
    controller = Feedback(model, seed)
    frames, stats = simulate(ground, [0, 0, 0, *seed[-1]], controller, duration=10)
    if len(frames) != 201 or len(controller.plans) != 51:
        raise ValueError("Incomplete simulation")
    return frames, np.array(controller.plans), stats


def trial(model, w, d):
    bearing = w[4]["bearing_deg"]

    def velocity(r):
        a = np.radians(bearing - r["bearing_deg"])
        return r["speed_mps"] * np.array([np.cos(a), np.sin(a)])

    seed = np.array([velocity(f) for f in w[:5]])
    frames, plans, stats = rollout(model, seed)
    # Future measurements enter only in the post-run comparison.
    v = np.array([velocity(f) for f in w])
    xy = local_path(np.r_[0j, d], bearing)
    gps = np.column_stack([xy.real, xy.imag])
    recorded = np.array([predict(model, v[i : i + 5]) for i in range(11)])
    np.testing.assert_allclose(plans[0], recorded[0], atol=1e-4)
    return {
        "seed": seed.tolist(),
        "frames": frames[:, :17].tolist(),
        "plans": plans.tolist(),
        "stats": stats,
        "gps": gps.tolist(),
        "recorded": recorded.tolist(),
    }


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    model = network()
    model.load_state_dict(
        torch.load(MODELS / "early.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    results = {}
    with connect(FROZEN) as db:
        for r, w, d in windows(db, "validation"):
            n = r["run_number"]
            if r["day"] == "2026-03-14" and STARTS.get(n) == w[4]["seq"]:
                result = trial(model, w, d)
                results[n] = result
                f = np.array(result["frames"])[::20]
                print(n, "time,x,y,speed,yaw,lean,curvature")
                print(
                    np.column_stack(
                        (f[:, :3], np.linalg.norm(f[:, 4:6], axis=1), f[:, [8, 9, 13]])
                    ).round(3)
                )
                print("GPS", np.array(result["gps"]).round(1))
    if results.keys() != STARTS.keys():
        raise ValueError("Missing validation sequence")
    (DEST / "runs.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
