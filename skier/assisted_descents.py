"""Replay the original full-descent launch manifest with the assisted skier."""

import argparse
import json
import subprocess
import sys
from hashlib import sha256

from .assisted import output_folder
from .free import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    root = output_folder(args.full)
    checkpoint = root / "assisted.pt"
    source = ROOT / "descent/manifest.json"
    folder = root / "descent"
    report = {
        "checkpoint": sha256(checkpoint.read_bytes()).hexdigest(),
        "source_manifest": sha256(source.read_bytes()).hexdigest(),
        "groups": {},
    }
    for name, group in json.loads(source.read_text())["groups"].items():
        trials = group["trials"]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "skier.descent",
                "--full" if args.full else "--assisted",
                "--margin",
                str(group["margin"]),
                *trials,
            ],
            check=True,
        )
        results = {}
        for key in trials:
            data = json.loads((folder / f"{key}.json").read_text())
            if f"{data['launch']}-{data['seed']}" != key:
                raise ValueError(f"Mismatched trial {key}")
            results[key] = data["metrics"]
        report["groups"][name] = {"margin": group["margin"], "trials": results}
        print(name, sum(m["arrived"] for m in results.values()), "/", len(results))
    (folder / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
