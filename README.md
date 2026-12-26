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

## From reconstruction to turn detection

After the initial Gaussian grid and CPU review, run `python -m experiments.probability.reliability` for validation diagnostics and `python -m experiments.probability.infer` for separate training and validation estimates. Both use the selected A+ 3 × 128 checkpoint with seed 2028. Outputs stay in `internal-docs/reconstruction/probability/`.

Each JSONL record corresponds to one track in split order. Each estimate references the preceding observed index and gives relative east/north displacement, velocity, bearing and a first-order angular uncertainty score in degrees. Unsupported gaps stay empty. Use the score to rank reconstructions. Its probability coverage varies by context.

## Turn candidates

Run `python -m signals.turns` on the six phone recordings to generate the interactive review and per-arc and per-run CSVs under `internal-docs/turns/`. With the validation estimates available, add `--slopes` to generate separate observed and reconstruction-assisted CSV rows for each validation track.

Each candidate spans consecutive nonzero heading increments with the same sign. Effective radius is arc length divided by absolute heading change in radians. Speed loss is entry minus exit speed. The local curvature coefficient of variation measures within-arc consistency. The run summary uses median absolute deviations across arcs bounded by reversals at both ends. Phone heading evidence assumes independent endpoint errors. It is a relative score, not a probability of a ski turn.
