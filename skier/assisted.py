"""Train Cypress steering with GPS reconstruction and a measured control."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from signals.style import winter

from .free import ROOT, SEED, Site, examples
from .recent import TRAIN, VALIDATION, fit

OUT = ROOT / "assisted"
CHECKPOINT = OUT / "assisted.pt"


def output_folder(full):
    return ROOT / "reconstructed" if full else OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include reconstructed histories")
    args = parser.parse_args()
    folder = output_folder(args.full)
    folder.mkdir(parents=True, exist_ok=True)
    site = Site()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validation = examples(site, VALIDATION)
    report = {"full": args.full, "device": device, "validation_n": len(validation[0]), "fits": {}}
    for assisted in (True, False):
        name = "assisted" if assisted else "measured"
        counts = Counter()
        x, y, speed, days = examples(
            site, TRAIN, include_dates=True, assisted=assisted, full=assisted and args.full, counts=counts
        )
        if assisted and not any(k[-1] == "0" for k in counts):
            raise ValueError("No reconstructed targets available")
        if args.full and assisted:
            if len(days) != 3718 or sum(counts.values()) != 3718:
                raise ValueError(f"Expected all 3718 frozen training windows, got {len(days)}")
        elif any("0" in k[:2] for k in counts):
            raise ValueError("Unexpected inferred input history")
        early = torch.tensor([winter(d) == 2024 for d in days], device=device)
        x, y, speed = (v.to(device) for v in (x, y, speed))
        for seed in range(SEED, SEED + 5):
            model, score = fit(x, y, speed, early, validation, 0.25, seed)
            key = name if seed == SEED else f"{name}-{seed}"
            path = folder / f"{key}.pt"
            torch.save(model.state_dict(), path)
            report["fits"][key] = dict(
                seed=seed,
                n=len(days),
                observed_masks=counts,
                validation=score,
                sha256=sha256(path.read_bytes()).hexdigest(),
            )
            print(key, len(days), counts, score, flush=True)
    (folder / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
