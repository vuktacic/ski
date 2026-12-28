"""Evaluate gentler heading targets and earlier clearance intervention."""

import json

import torch

from .free import ROOT, SEED, Site, network, starts, trial
from .recent import VALIDATION, style_comparison

OPTIONS = {
    "baseline": {},
    "gentler": {"turn_scale": 0.65},
    "earlier_guard": {"clearance": 6.0},
    "combined": {"turn_scale": 0.65, "clearance": 6.0},
}


def main():
    folder = ROOT / "refine"
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / "recent"
    model = network().eval()
    model.load_state_dict(torch.load(source / "recent.pt", weights_only=True))
    site = Site()
    initial = json.loads((source / "scores.json").read_text())["recent"]["runs"]
    results = {}
    for name, options in OPTIONS.items():
        runs = {}
        for key, start in starts():
            if key[:10] not in VALIDATION:
                continue
            if name == "baseline":
                metrics = initial[key]
                if "flags" in metrics:
                    (folder / f"{name}-{key}.json").write_bytes(
                        (source / f"recent-{key}.json").read_bytes()
                    )
            else:
                try:
                    result = trial(site, model, start, SEED, **options)
                except ValueError as exc:
                    if str(exc) != "Stopped":
                        raise
                    metrics = {"stopped": True}
                else:
                    metrics = result["metrics"]
                    (folder / f"{name}-{key}.json").write_text(
                        json.dumps(result, allow_nan=False)
                    )
            runs[key] = metrics
            print(name, key, metrics, flush=True)
        results[name] = {"runs": runs}
        (folder / "scores.json").write_text(json.dumps(results, indent=2))
    style = style_comparison(folder, results)
    (folder / "style.json").write_text(json.dumps(style, indent=2))
    print(style)


if __name__ == "__main__":
    main()
