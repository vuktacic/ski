"""Run .venv/bin/python -m signals.check_loss from the project root."""

import json
from pathlib import Path
import torch
from midpoint import mlp, objective, training_scales

rows = [
    json.loads(line)
    for line in Path("internal-docs/reconstruction/midpoints.jsonl")
    .read_text()
    .splitlines()
]
residuals = torch.tensor([r["residual"] for r in rows], dtype=torch.float64)
baseline = torch.tensor([r["baseline"] for r in rows], dtype=torch.float64)
scales = training_scales(residuals)
print(scales)
zero = torch.zeros_like(residuals)
assert torch.allclose(
    objective(zero, residuals, scales), torch.tensor(1.0, dtype=torch.float64)
)
assert objective(residuals, residuals, scales) == 0
assert torch.allclose(
    objective(zero, residuals, scales),
    objective(baseline, baseline + residuals, scales),
)
for k in [0, 2]:
    errors = residuals[:, k : k + 2].square().sum(1)
    print("raw share", errors.sum() / residuals.square().sum())
    print("scaled contribution", (errors.mean() / scales[k] ** 2) / 2)
for n in [6, 7, 8, 12, 13, 14]:
    assert mlp(n)(torch.zeros(3, n)).shape == (3, 4)
