"""Uninterrupted Cypress descents using the frozen hybrid controller."""

import argparse
import json
import multiprocessing as mp

import numpy as np
import torch

from dataset.loader import connect
from dataset.quality import FROZEN
from terrain.surface import Terrain

from .corridors import lookup
from .evaluate import CHECKPOINT
from .free import ROOT, Policy, Site, network, turns
from .mountain import project_fixes
from .refine import OPTIONS
from .skis import simulate

OUT = ROOT / "descent"
DURATION = 360
# Local coordinates of the main base area, used only after the simulation.
BASE = np.array([-340.0, -430.0])


def launches():
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where resort='Cypress Mountain' order by day,run_number"
        ):
            fix = db.execute(
                "select * from assessed where run_id=? and observed and eligible and speed_mps>=5 order by seq limit 1",
                (r["run_id"],),
            ).fetchone()
            if fix:
                yield f"{r['day']}-{r['run_number']}", project_fixes([fix])[0]


def arrival_time(f):
    """First entry into the low part of the main base, independent of later motion."""
    distance = np.linalg.norm(f[:, 1:3] - BASE, axis=1)
    at_base = np.flatnonzero((distance <= 125) & (f[:, 3] <= 925))
    return float(f[at_base[0], 0]) if len(at_base) else None


def run(job):
    key, start, seed = job
    policy = Policy(site, ground, model, seed, **OPTIONS["combined"])
    f, _ = simulate(ground, start, policy, duration=DURATION, keep_stops=True)
    hits = (
        (site.mask[lookup(site.g, f[:, 17:].reshape(-1, 2))] >= 2)
        .reshape(-1, 4)
        .any(axis=1)
    )
    arrival_s = arrival_time(f)
    flags = np.flatnonzero(hits).tolist()
    guards = [i for i in policy.interventions if i * 4 < len(f) - 1]
    metrics = {
        "arrival_s": arrival_s,
        "arrived": arrival_s is not None,
        "seconds": f[-1, 0],
        "drop": f[0, 3] - f[-1, 3],
        "distance": np.linalg.norm(np.diff(f[:, 1:3], axis=0), axis=1).sum(),
        "flags": len(flags),
        "interventions": len(guards),
        "turns": turns(f).round(1).tolist(),
    }
    name = f"{key}-{seed}"
    data = {
        "metrics": metrics,
        "frames": f[:, :17].tolist(),
        "seed": seed,
        "guard_ticks": guards,
        "flag_frames": flags,
        "launch": key,
    }
    (output_dir / f"{name}.json").write_text(json.dumps(data, allow_nan=False))
    return (
        name,
        metrics["arrived"],
        round(f[-1, 0]),
        f[-1, 1:4].round().astype(int).tolist(),
        round(metrics["drop"]),
        len(flags),
        len(metrics["turns"]),
    )


def main():
    global model, site, ground, output_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launches", nargs="+", metavar="YYYY-MM-DD-RUN-SEED")
    parser.add_argument(
        "--margin",
        type=int,
        choices=(50, 80),
        default=50,
        help="Leave room for the 42 m terrain rays around the physics grid",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assisted", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    output_dir = OUT
    checkpoint = CHECKPOINT
    if args.assisted or args.full:
        from .assisted import output_folder

        checkpoint = output_folder(args.full) / "assisted.pt"

        output_dir = checkpoint.parent / "descent"
    torch.set_num_threads(1)
    model = network().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    output_dir.mkdir(exist_ok=True)
    site = Site()
    m = args.margin
    ground = Terrain(site.g.z[m:-m, m:-m], site.g.west + m, site.g.north - m)
    available = dict(launches())
    jobs = []
    for spec in args.launches:
        key, seed = spec.rsplit("-", 1)
        jobs.append((key, available[key], int(seed)))
    with mp.get_context("fork").Pool(min(5, len(jobs))) as pool:
        for result in pool.imap_unordered(run, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
