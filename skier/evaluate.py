"""Frozen Cypress evaluation. Run with python -m skier.evaluate."""

import argparse
import json
import multiprocessing as mp
from hashlib import sha256

import numpy as np
import torch

from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN

from .free import ROOT, Site, network, trial
from .mountain import project_fixes
from .recent import VALIDATION
from .refine import OPTIONS

OUT = ROOT / "evaluation"
CHECKPOINT = ROOT / "recent/recent.pt"
SEEDS = range(2029, 2033)


def launches():
    with connect(FROZEN) as db:
        for r in db.execute(
            "select * from runs where split='train' and resort='Cypress Mountain' order by day,run_number"
        ):
            if r["day"] not in VALIDATION:
                continue
            first = next(quality_windows(db, r["run_id"], 21), None)
            end = -np.inf
            for w in quality_windows(db, r["run_id"], 13):
                if w[0]["time_s"] < end:
                    continue
                end = w[-1]["time_s"]
                key = f"{r['day']}-{r['run_number']}-{w[0]['seq']}"
                yield (
                    key,
                    {
                        "gps": project_fixes(w).tolist(),
                        "development": bool(first and first[0]["seq"] == w[0]["seq"]),
                    },
                )


def run(job):
    key, start, seed = job
    result = trial(site, model, start, seed, keep_stops=True, **OPTIONS["combined"])
    name = f"{key}-{seed}"
    (output_dir / f"{name}.json").write_text(json.dumps(result, allow_nan=False))
    m = result["metrics"]
    return name, m["seconds"], m["flags"], m["interventions"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assisted", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    global site, model, output_dir
    output_dir = OUT
    checkpoint = CHECKPOINT
    if args.assisted or args.full:
        from .assisted import output_folder

        checkpoint = output_folder(args.full) / "assisted.pt"

        output_dir = checkpoint.parent / "evaluation"
    torch.set_num_threads(1)
    model = network().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    site = Site()
    data = dict(launches())
    for item in data.values():
        site.patch(item["gps"][0][1:3])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "starts": data,
        "options": OPTIONS["combined"],
        "seeds": list(SEEDS),
        "checkpoint": sha256(checkpoint.read_bytes()).hexdigest(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    jobs = [(key, item["gps"][0], seed) for key, item in data.items() for seed in SEEDS]
    print(len(jobs), flush=True)
    # Share the immutable terrain and CPU weights on Linux.
    with mp.get_context("fork").Pool(6) as pool:
        for result in pool.imap_unordered(run, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
