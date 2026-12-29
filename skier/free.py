"""Terrain-conditioned stochastic steering on Cypress. No destination or future fixes."""

import argparse
import json
from collections import deque

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from terrain import OUT
from terrain.raster import read
from terrain.surface import Terrain

from .avoidance import Planner
from .corridors import MAP, layers, lookup, masks
from .forecast import OUT as FORECAST
from .mountain import project_fixes, surface
from .skis import simulate

ROOT = FORECAST / "free"
ANGLES = np.arange(-60, 61, 12)
RAYS = np.radians(np.arange(-90, 91, 30))
SEED = 2028
BOUNDS = (-1850, -1100, 1450, 1650)


def angle(v):
    return np.arctan2(v[..., 1], v[..., 0])


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def network():
    return nn.Sequential(
        nn.Linear(11, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, len(ANGLES) + 1),
    )


class Site:
    def __init__(self):
        ground = Terrain.load()
        self.g = surface(ground, BOUNDS)
        w, s, e, n = BOUNDS
        canopy = read(OUT / "canopy_height.tif")[
            2500 - n : 2500 - s, 2500 + w : 2500 + e
        ]
        self.mask = masks(self.g, canopy, *layers(MAP))[0]
        self.clear = distance_transform_edt(np.pad(self.mask < 2, 1))[1:-1, 1:-1]

    def features(self, pos, v, previous):
        a = angle(v)
        rays = a + RAYS
        d = np.arange(2, 43, 2)[:, None]
        xy = pos + d[:, :, None] * np.stack([np.cos(rays), np.sin(rays)], axis=1)
        blocked = (
            self.mask[lookup(self.g, xy.reshape(-1, 2))].reshape(-1, len(rays)) >= 2
        )
        lengths = np.where(blocked, d, 44).min(axis=0)
        n = self.g.normal(*pos)
        downhill = 9.81 * n[2] * n[:2]
        f = v / np.linalg.norm(v)
        return np.r_[
            (np.linalg.norm(v) - 12) / 4,
            wrap(a - angle(previous)) / 0.4,
            downhill @ f / 3,
            downhill @ [-f[1], f[0]] / 3,
            lengths / 22 - 1,
        ]

    def patch(self, pos):
        x, y = np.rint(pos).astype(int)
        z, _, _ = self.g.patch(x - 500, y - 500, x + 500, y + 500)
        return Terrain(z[::-1], x - 500, y + 500)


def training_windows(db, run_id, assisted, *, full=False):
    """Full reconstruction also admits estimates in the two history slots."""
    for w in quality_windows(db, run_id, 4, assisted=assisted or full):
        if full or (w[0]["observed"] and w[1]["observed"]):
            yield w


def examples(site, dates=None, include_dates=False, *, assisted=False, full=False, counts=None):
    from pyproj import Transformer

    from terrain import ORIGIN

    proj = Transformer.from_crs(4326, 3157, always_xy=True)
    features, labels, speeds, days = [], [], [], []
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where split='train' and resort='Cypress Mountain' order by run_id"
        ):
            if r["day"] >= "2025" if dates is None else r["day"] not in dates:
                continue
            for w in training_windows(db, r["run_id"], assisted, full=full):
                now = w[1]
                lon, lat = now["lon"], now["lat"]
                xy = np.array(proj.transform(lon, lat))
                north = np.array(proj.transform(lon, lat + 1e-5)) - xy
                pos = xy - ORIGIN
                west, south, east, north_edge = BOUNDS
                if not (
                    west + 45 < pos[0] < east - 45
                    and south + 45 < pos[1] < north_edge - 45
                ):
                    continue
                if counts is not None:
                    provenance = "".join(str(f["observed"]) for f in w)
                    counts[provenance] += 1
                az = np.arctan2(*north) + np.radians([f["bearing_deg"] for f in w])
                velocity = now["speed_mps"] * np.column_stack([np.sin(az), np.cos(az)])
                features.append(site.features(pos, velocity[1], velocity[0]))
                labels.append(np.argmin(abs(ANGLES - np.degrees(wrap(az[1] - az[3])))))
                days.append(r["day"])
                speeds.append((w[3]["speed_mps"] - 12) / 4)
    tensors = (
        torch.tensor(np.stack(features), dtype=torch.float32),
        torch.tensor(labels),
        torch.tensor(speeds),
    )

    return (*tensors, days) if include_dates else tensors


def train(site):
    torch.manual_seed(SEED)
    x, y, s = examples(site)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = network().to(device)
    x, y, s = x.to(device), y.to(device), s.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(45):
        for idx in torch.randperm(len(x), device=device).split(128):
            out = model(x[idx])
            loss = nn.functional.cross_entropy(
                out[:, :-1], y[idx]
            ) + nn.functional.mse_loss(out[:, -1], s[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(device, len(x), torch.bincount(y).tolist(), flush=True)
    torch.save(model.cpu().state_dict(), ROOT / "policy.pt")
    return model.eval()


class Policy:
    def __init__(self, site, ground, model, seed, turn_scale=1.0, clearance=4.0):
        self.site, self.g, self.model = site, ground, model
        self.rng = np.random.default_rng(seed)
        self.history = deque(maxlen=6)
        self.decisions = []
        self.trace = None
        self.tick = 0
        west = int(ground.west - site.g.west)
        north = int(site.g.north - ground.north)
        self.guard = Planner(
            ground,
            site.mask[
                north : north + ground.z.shape[0], west : west + ground.z.shape[1]
            ],
        )
        self.interventions = []
        self.turn_scale = turn_scale
        self.clearance = clearance

    def screen(self, pos, v, target):
        # Predict candidate arcs and their straight exits. Penalize close obstacles
        # and uphill exits without specifying any destination or turn sequence.
        speed = np.linalg.norm(v)
        a = angle(v)
        t = np.arange(0.1, 3.51, 0.1)[:, None]
        yaw = a + np.minimum(t / 2, 1) * np.radians(ANGLES * self.turn_scale)
        length = speed + (target - speed) * np.minimum(t / 2, 1)
        paths = pos + np.cumsum(
            0.1 * length[..., None] * np.stack([np.cos(yaw), np.sin(yaw)], axis=-1),
            axis=0,
        )
        ix = lookup(self.site.g, paths.reshape(-1, 2))
        clearance = self.site.clear[ix].reshape(len(t), -1).min(axis=0)
        height = self.site.g.z[ix].reshape(len(t), -1)[-1]
        drop = self.g.height(*pos) - height
        return (
            2 * np.minimum(clearance - 3, 0)
            - 0.09 * np.maximum(0, 9 - clearance) ** 2
            + 0.24 * drop
        )

    @torch.inference_mode()
    def __call__(self, col, row, vx, vy, speed, p):
        pos = np.array([col + self.g.west, self.g.north - row])
        v = np.array([vx, vy])
        self.history.append(v)
        h = np.linalg.norm(v)
        if h < 0.5:
            raise ValueError("Stopped")
        if self.tick % 10 == 0:
            x = self.site.features(pos, v, self.history[0])
            if self.trace is not None:
                rays = angle(v) + RAYS
                self.trace["rays"].append(
                    pos
                    + ((x[4:] + 1) * 22)[:, None]
                    * np.column_stack([np.cos(rays), np.sin(rays)])
                )
            output = self.model(torch.tensor(x, dtype=torch.float32)).numpy()
            self.target = np.clip(12 + 4 * output[-1], 7, 16)
            logits = output[:-1] + self.screen(pos, v, self.target)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            turn = self.rng.choice(ANGLES, p=probs)
            self.goal = angle(v) + np.radians(turn * self.turn_scale)
            self.decisions.append(
                [
                    self.tick / 5,
                    int(turn),
                    float(self.target),
                    output[:-1].tolist(),
                    probs.tolist(),
                ]
            )
        remaining = (10 - self.tick % 10) / 5
        self.tick += 1
        k = wrap(self.goal - angle(v)) / (max(0.55, remaining) * speed)
        n = self.g.normal(*pos)
        free = (
            9.81 * (v @ n[:2]) / (n[2] * speed)
            - p.glide * 9.81 * n[2]
            - 0.5 * p.rho * p.cda * speed**2 / p.mass
        )
        brake = (free + (h - self.target) / 1.3) / (p.grip * 9.81 * n[2])
        # Check the requested arc and its exit on every physics control tick.
        t = np.arange(0.1, 2.11, 0.1)
        yaw = angle(v) + np.minimum(t, remaining) * np.clip(
            k * speed, -8 / speed, 8 / speed
        )
        pts = pos + 0.1 * h * np.cumsum(
            np.column_stack([np.cos(yaw), np.sin(yaw)]), axis=0
        )
        if self.trace is not None:
            self.trace["projection"].append(pts)
        if self.site.clear[lookup(self.site.g, pts)].min() < self.clearance:
            self.interventions.append(self.tick - 1)
            return self.guard(col, row, vx, vy, speed, p)
        self.guard.previous = k
        return k, np.clip(brake, 0, 1)


def starts():
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where split='train' and day>='2025' and resort='Cypress Mountain' order by day,run_number"
        ):
            w = next(quality_windows(db, r["run_id"], 21), None)
            if w:
                yield f"{r['day']}-{r['run_number']}", project_fixes(w[:1])[0]


def turns(f):
    # Directional changes of at least 20 degrees between successive extrema.
    yaw = np.degrees(np.unwrap(angle(f[:, 4:6])))
    pivots = [0]
    for i, a in enumerate(yaw):
        diff = a - yaw[pivots[-1]]
        if len(pivots) > 1 and diff * (yaw[pivots[-1]] - yaw[pivots[-2]]) >= 0:
            pivots[-1] = i
        elif abs(diff) >= 20:
            pivots.append(i)
    return np.diff(yaw[pivots])


def trial(site, model, start, seed, *, keep_stops=False, **policy_options):
    ground = site.patch(start[1:3])
    policy = Policy(site, ground, model, seed, **policy_options)
    f, _ = simulate(ground, start, policy, duration=30, keep_stops=keep_stops)
    v = np.linalg.norm(f[:, 4:6], axis=1)
    pads = f[:, 17:].reshape(-1, 2)
    hits = (site.mask[lookup(site.g, pads)] >= 2).reshape(-1, 4).any(axis=1)
    metrics = {
        "seconds": f[-1, 0],
        "min_speed": v.min(),
        "max_speed": v.max(),
        "drop": f[0, 3] - f[-1, 3],
        "turns": turns(f).round(1).tolist(),
        "flags": int(hits.sum()),
        "interventions": sum(i < 150 for i in policy.interventions),
    }
    return {
        "metrics": metrics,
        "frames": f[:, :17].tolist(),
        "decisions": policy.decisions,
        "seed": seed,
        "guard_ticks": policy.interventions,
        "flag_frames": np.flatnonzero(hits).tolist(),
    }


def check_policy(site):
    model = network()
    model.load_state_dict(
        torch.load(ROOT / "policy.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    start = dict(starts())["2025-01-11-7"]
    results = {}
    for seed in [SEED + 1, SEED + 2, SEED]:
        name = str(seed)
        if seed == SEED:
            # Uniform turn scores and a 12 m/s target, retaining terrain costs.
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
            name = "terrain_only"
        results[name] = trial(site, model, start, seed)["metrics"]
    (ROOT / "sensitivity.json").write_text(json.dumps(results, allow_nan=False))


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-policy", action="store_true")
    args = parser.parse_args()
    site = Site()
    if args.check_policy:
        check_policy(site)
        return
    model = train(site)
    for name, start in starts():
        result = trial(site, model, start, SEED)
        print(name, result["metrics"], flush=True)
        (ROOT / (name + ".json")).write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
