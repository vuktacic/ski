"""Replay the original full-descent launch manifest with the assisted skier."""

import json
import subprocess
import sys
from hashlib import sha256

from .assisted import CHECKPOINT, OUT
from .free import ROOT


def main():
    source = ROOT / "descent/manifest.json"
    folder = OUT / "descent"
    report = {
        "checkpoint": sha256(CHECKPOINT.read_bytes()).hexdigest(),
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
                "--assisted",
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
