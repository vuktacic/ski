"""Run .venv/bin/python -m experiments.controlled.train"""

from local_paths import ARCHIVED_SOURCE, RECONSTRUCTION
from ..first import train as base
from pathlib import Path
import json
from hashlib import sha256
import torch

OUT = (RECONSTRUCTION / "controlled")
PLAN = [("A+context", "direct"), ("B", "direct"), ("C", "direct"), ("A", "residual")]


def data():
    torch.set_num_threads(1)
    root = base.ROOT
    original = json.loads((root / "first/results.json").read_text())
    for f, h in original["hashes"].items():
        sources = [root / f]
        if f == "train.py":
            # Existing runs recorded the original local script before it was packaged.
            sources = [Path(base.__file__), ARCHIVED_SOURCE / "first" / f]
        assert any(
            p.is_file() and sha256(p.read_bytes()).hexdigest() == h for p in sources
        )
    assert original["seed"] == base.SEED and original["patience"] == base.PATIENCE
    schema = json.loads((root / "schema.json").read_text())
    rows = [json.loads(s) for s in (root / "midpoints.jsonl").read_text().splitlines()]
    split = json.loads((root / "split.json").read_text())
    valid, _ = base.validation(split)
    assert (
        sha256(json.dumps(valid, sort_keys=True).encode()).hexdigest()
        == original["validation_sha256"]
    )
    assert all(split[r["day"]] == "train" for r in rows)
    return (
        original,
        schema,
        base.tensors(rows, schema),
        base.tensors(valid, schema),
        valid,
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    original, schema, train, val, _ = data()
    base.OUT = OUT
    scales = base.training_scales(train[2])
    assert scales.tolist() == original["scales"]
    result = {**original["fits"]}
    for variant, arm in PLAN:
        key = f"{variant}_{arm}"
        if (OUT / f"{key}.pt").exists():
            raise FileExistsError(key)
        r = base.fit(train, val, schema, variant, arm, scales)
        result[key] = r
        (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(key, r["epoch"], r["loss"], r["seconds"], flush=True)
