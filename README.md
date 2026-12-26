# Ski

Offline analysis of ski turns and reconstruction of missing GPS fixes. Keep recordings in `data/` and local results in `internal-docs/`. Both directories are ignored.

## Setup

Run from the repository root with Python 3.12 and PyTorch (tested with 2.8.0). Training uses a CUDA GPU. The unit tests require no recordings or GPU.

```sh
python -m unittest discover
```

## Workflow

- Inspect exported ZIPs with `python audit.py` for Slopes and `python sensor_audit.py` for phone recordings. The phone labs use specific run indices and time windows. Some signal diagnostics expect local annotations in `internal-docs/run2-transitions.json` or `run3-transitions.json` with a `rounded_seconds` array.
- Run `python reconstruct.py` then `python features.py` to create training examples. The research scripts check the original 20-day split and sample counts. Review these assumptions before using other recordings.
- Start with `python -m experiments.first.train`. Later experiments reuse its normalization scales. The controlled, context and mixed packages compare features and gap patterns.
- Run `python -m experiments.grid.train` then `python -m experiments.grid.verify` for deterministic selection. The separate holdout command evaluates the locked model once. Reserve fresh days for future independent evaluation.
- Run `python -m experiments.probability.train` for the first five configurations and `python -m experiments.probability.expand` for the rest. Use `python -m experiments.probability.review --all` to verify all 216 checkpoints on CPU. The probabilistic comparison uses validation days only.

Errors measure agreement with hidden GPS readings. Reconstructed fixes are estimates and should remain separate from observed data.
