"""Compare measured and assisted training on matching trials and surviving openings."""

import argparse
import json
from hashlib import sha256
from statistics import mean

import numpy as np
import torch

from .assisted import output_folder
from .free import ROOT
from .score_eval import profile, sample


def load(path):
    return json.loads(path.read_text())


def changes(before, after, field):
    if before.keys() != after.keys():
        raise ValueError("Trial IDs differ")
    return {
        "measured": sum(r[field] for r in before.values()),
        "assisted": sum(r[field] for r in after.values()),
        "gained": sum(after[k][field] and not before[k][field] for k in before),
        "lost": sum(before[k][field] and not after[k][field] for k in before),
        "attempts": len(before),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    root = output_folder(args.full)
    checkpoint = root / "assisted.pt"
    training = load(root / "training.json")
    fits = training["fits"]
    # Torch archive bytes can differ when the filename changes.
    def weights(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    torch.testing.assert_close(
        weights(root / "measured.pt"), weights(ROOT / "recent/recent.pt"), rtol=0, atol=0
    )
    dirs = [ROOT, root]
    manifests = [load(d / "evaluation/manifest.json") for d in dirs]
    long = [load(d / "descent/manifest.json") for d in dirs]
    for short, full, path in zip(
        manifests, long, [ROOT / "recent/recent.pt", checkpoint]
    ):
        digest = sha256(path.read_bytes()).hexdigest()
        if short["checkpoint"] != digest or full["checkpoint"] != digest:
            raise ValueError("Evaluation checkpoint mismatch")
    if fits["assisted"]["sha256"] != manifests[1]["checkpoint"]:
        raise ValueError("Training checkpoint mismatch")
    for k in ("seeds", "starts", "options"):
        if manifests[0][k] != manifests[1][k]:
            raise ValueError(f"Unmatched {k}")

    scores = [load(d / "evaluation/scores.json") for d in dirs]
    short = [s["runs"] for s in scores]
    result = {key: changes(*short, key) for key in ("complete", "clear")}
    result["validation_mean"] = {}
    for name in ("measured", "assisted"):
        rows = [v["validation"] for k, v in fits.items() if k.split("-")[0] == name]
        result["validation_mean"][name] = {k: mean(r[k] for r in rows) for k in rows[0]}
    result["descents"] = {}
    for name, g in long[0]["groups"].items():
        h = long[1]["groups"][name]
        if g["margin"] != h["margin"]:
            raise ValueError("Terrain margin mismatch")
        result["descents"][name] = changes(g["trials"], h["trials"], "arrived")

    # Require both policies and all sampling seeds to cover the same recorded opening.
    measured, original, assisted = [], [], []
    for key, item in manifests[0]["starts"].items():
        gps = np.asarray(item["gps"])
        names = [f"{key}-{seed}" for seed in manifests[0]["seeds"]]
        if any(r[n]["seconds"] < gps[-1, 0] for r in short for n in names):
            continue
        measured.append(gps[:, [0, 3, 4]])
        for d, windows in zip(dirs, (original, assisted)):
            for n in names:
                f = np.asarray(load(d / "evaluation" / f"{n}.json")["frames"])
                windows.append(sample(f, gps[:, 0]))
    result["matched_openings"] = {
        "recorded": profile(measured),
        "measured": profile(original),
        "assisted": profile(assisted),
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    (root / "comparison.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
