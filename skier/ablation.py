"""Attribution ablations on the frozen 104 short trials and 24 full descents.

Isolates the causal contribution of the neural network, the 3.5 s terrain
screening heuristic, and the 2.1 s clearance override controller.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from terrain.surface import Terrain

from .corridors import lookup
from .descent import BASE, DURATION, arrival_time, launches as descent_launches
from .evaluate import SEEDS, launches as short_launches
from .free import ANGLES, ROOT, Policy, Site, angle, network, turns, wrap
from .refine import OPTIONS
from .score_eval import outcome, profile, sample, summarize
from .skis import simulate

OUT = ROOT / "overnight" / "ablation"


class AblatedPolicy(Policy):
    def __init__(
        self,
        site,
        ground,
        model,
        seed,
        *,
        use_screen=True,
        use_guard=True,
        turn_scale=0.65,
        clearance=6.0,
    ):
        super().__init__(
            site, ground, model, seed, turn_scale=turn_scale, clearance=clearance
        )
        self.use_screen = use_screen
        self.use_guard = use_guard

    def screen(self, pos, v, target):
        if not self.use_screen:
            return np.zeros(len(ANGLES))
        return super().screen(pos, v, target)

    @torch.inference_mode()
    def __call__(self, col, row, vx, vy, speed, p):
        if self.use_guard:
            return super().__call__(col, row, vx, vy, speed, p)
        pos = np.array([col + self.g.west, self.g.north - row])
        v = np.array([vx, vy])
        self.history.append(v)
        h = np.linalg.norm(v)
        if h < 0.5:
            raise ValueError("Stopped")
        if self.tick % 10 == 0:
            x = self.site.features(pos, v, self.history[0])
            output = self.model(torch.tensor(x, dtype=torch.float32)).numpy()
            self.target = np.clip(12 + 4 * output[-1], 7, 16)
            logits = output[:-1] + self.screen(pos, v, self.target)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            turn = self.rng.choice(ANGLES, p=probs)
            self.goal = angle(v) + np.radians(turn * self.turn_scale)
            self.decisions.append([self.tick / 5, int(turn), float(self.target)])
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
        return k, np.clip(brake, 0, 1)


def _run_short(job):
    key, start, seed = job
    ground = _site.patch(start[1:3])
    policy = AblatedPolicy(
        _site,
        ground,
        _model,
        seed,
        use_screen=_cfg["use_screen"],
        use_guard=_cfg["use_guard"],
        **OPTIONS["combined"],
    )
    f, _ = simulate(ground, start, policy, duration=30, keep_stops=True)
    pads = f[:, 17:].reshape(-1, 2)
    hits = (_site.mask[lookup(_site.g, pads)] >= 2).reshape(-1, 4).any(axis=1)
    run = {
        "metrics": {
            "seconds": float(f[-1, 0]),
            "drop": float(f[0, 3] - f[-1, 3]),
            "flags": int(hits.sum()),
            "interventions": sum(i < 150 for i in policy.interventions),
        },
        "frames": f[:, :17].tolist(),
        "guard_ticks": policy.interventions,
        "flag_frames": np.flatnonzero(hits).tolist(),
    }
    return f"{key}-{seed}", outcome(run), f[:, :6]


def _run_descent(job):
    key, start, seed, margin = job
    m = margin
    ground = Terrain(_site.g.z[m:-m, m:-m], _site.g.west + m, _site.g.north - m)
    policy = AblatedPolicy(
        _site,
        ground,
        _model,
        seed,
        use_screen=_cfg["use_screen"],
        use_guard=_cfg["use_guard"],
        **OPTIONS["combined"],
    )
    f, _ = simulate(ground, start, policy, duration=DURATION, keep_stops=True)
    hits = (
        (_site.mask[lookup(_site.g, f[:, 17:].reshape(-1, 2))] >= 2)
        .reshape(-1, 4)
        .any(axis=1)
    )
    arrival_s = arrival_time(f)
    guards = [i for i in policy.interventions if i * 4 < len(f) - 1]
    return f"{key}-{seed}", {
        "arrived": arrival_s is not None,
        "arrival_s": arrival_s,
        "seconds": float(f[-1, 0]),
        "drop": float(f[0, 3] - f[-1, 3]),
        "distance": float(np.linalg.norm(np.diff(f[:, 1:3], axis=0), axis=1).sum()),
        "flags": int(hits.sum()),
        "interventions": len(guards),
        "turns": len(turns(f)),
    }


CONFIGS = {
    "terrain_only": dict(checkpoint=None, use_screen=True, use_guard=True),
    "bc3718_no_screen": dict(
        checkpoint=ROOT / "reconstructed/assisted.pt", use_screen=False, use_guard=True
    ),
    "bc3718_pure_nn": dict(
        checkpoint=ROOT / "reconstructed/assisted.pt", use_screen=False, use_guard=False
    ),
}


def evaluate_variant(site, name, cfg, short_data, descent_manifest, descent_starts):
    global _site, _model, _cfg
    _site = site
    _cfg = cfg
    torch.set_num_threads(1)
    _model = network().eval()
    if cfg["checkpoint"] is None:
        with torch.no_grad():
            for param in _model.parameters():
                param.zero_()
    else:
        _model.load_state_dict(
            torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True)
        )

    short_jobs = [
        (key, item["gps"][0], seed)
        for key, item in short_data.items()
        for seed in SEEDS
    ]
    records = {}
    frames_map = {}
    with mp.get_context("fork").Pool(8) as pool:
        for run_id, rec, fr in pool.imap_unordered(_run_short, short_jobs):
            key = run_id.rsplit("-", 1)[0]
            records[run_id] = dict(rec, development=short_data[key]["development"])
            frames_map[run_id] = fr

    measured_openings, sim_openings = [], []
    for key, item in short_data.items():
        gps = np.array(item["gps"])
        pairs = []
        for seed in SEEDS:
            m = sample(frames_map[f"{key}-{seed}"], gps[:, 0])
            if m is not None:
                pairs.append(m)
        if len(pairs) == len(SEEDS):
            measured_openings.append(gps[:, [0, 3, 4]])
            sim_openings.extend(pairs)

    descents = {}
    for grp_name, group in descent_manifest["groups"].items():
        margin = group["margin"]
        jobs = []
        for spec in group["trials"]:
            key, seed = spec.rsplit("-", 1)
            jobs.append((key, descent_starts[key], int(seed), margin))
        grp_res = {}
        with mp.get_context("fork").Pool(6) as pool:
            for run_id, metrics in pool.imap_unordered(_run_descent, jobs):
                grp_res[run_id] = metrics
        descents[grp_name] = {
            "arrived": sum(v["arrived"] for v in grp_res.values()),
            "clear_arrived": sum(
                v["arrived"] and v["flags"] == 0 for v in grp_res.values()
            ),
            "attempts": len(grp_res),
            "trials": grp_res,
        }

    result = {
        "name": name,
        "all": summarize(list(records.values())),
        "new": summarize([r for r in records.values() if not r["development"]]),
        "recorded_style": profile(measured_openings),
        "simulated_style": profile(sim_openings),
        "descents": descents,
    }
    print(
        f"[{name}] clear={result['all']['clear']}/104 "
        f"complete={result['all']['complete']}/104 "
        f"overrides={result['all']['overrides']}/{result['all']['ticks']} "
        f"BM={descents['Black Mountain']['arrived']}/12 "
        f"Strachan={descents['Strachan']['arrived']}/12",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=list(CONFIGS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    site = Site()
    short_data = dict(short_launches())
    for item in short_data.values():
        site.patch(item["gps"][0][1:3])
    descent_manifest = json.loads((ROOT / "descent/manifest.json").read_text())
    descent_starts = dict(descent_launches())
    summary = {}
    for name in args.variants:
        res = evaluate_variant(
            site, name, CONFIGS[name], short_data, descent_manifest, descent_starts
        )
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=2, allow_nan=False))
        summary[name] = {
            "all": res["all"],
            "new": res["new"],
            "simulated_style": res["simulated_style"],
            "BM_arrived": res["descents"]["Black Mountain"]["arrived"],
            "Strachan_arrived": res["descents"]["Strachan"]["arrived"],
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
