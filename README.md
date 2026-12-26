# Ski

Offline tools for studying ski turns, reconstructing sparse GPS tracks and preparing for terrain-conditioned imitation learning. The current tools produce research outputs and separate gap estimates. Archive-wide dataset assembly is still open.

## Getting started

Use Python 3.12 and PyTorch (tested with 2.8.0). Training requires CUDA. Run commands from the repository root. Unit tests use synthetic inputs and require neither a GPU nor recordings.

```sh
python -m unittest discover
```

Keep recording ZIPs under `data/`. Private notes, split manifests, checkpoints, estimates and generated reports live under `internal-docs/`. Both directories are ignored. Start with `internal-docs/README.md` and the roadmap in `internal-docs/checklist.md`. Project decisions and research notes live under `project/` and `research/` inside that private directory. Generated files live under `internal-docs/artifacts/`. Shared paths are defined in `local_paths.py`.

## Repository map

| Location | Responsibility |
| --- | --- |
| `audit.py`, `sensor_audit.py` | Read Slopes and Android exports |
| `reconstruct.py`, `features.py`, `masking.py` | Coordinate transforms, mathematical interpolation, dataset splits and artificial gaps |
| `baseline.py`, `midpoint.py` | Phone acceleration baseline and shared neural network utilities |
| `signals/` | Phone labs, descriptive signal analysis and candidate turn metrics |
| `experiments/` | Training, verification and evaluation scripts by research question |
| `tests/` | Unit tests for shared code, signals and experiments |

## Inspect recordings and turns

Run `python audit.py` or `python sensor_audit.py` to inspect the relevant exports. The phone labs use specific run indices and time windows. Some diagnostics expect local annotations in `internal-docs/artifacts/annotations/run2-transitions.json` or `run3-transitions.json` with a `rounded_seconds` array.

| Command | Generated file under `internal-docs/artifacts/` |
| --- | --- |
| `python -m signals.explore` | `signals/experiment.html` |
| `python -m signals.turn_lab` | `signals/turn-lab.html` |
| `python -m signals.curvature` | `signals/curvature.html` |
| `python -m signals.turns` | `turns/review.html` and phone CSVs |
| `python -m signals.turns --slopes` | Same phone review plus validation-only CSVs using existing Slopes estimates |

Candidates span consecutive nonzero heading increments with the same sign. Effective radius is arc length divided by absolute heading change in radians. Speed loss is entry minus exit speed. The curvature coefficient of variation measures within-arc consistency. Run summaries use median absolute deviations across arcs bounded by reversals. Phone heading evidence assumes independent endpoint errors. GPS extrema are provisional turn references.

## Research workflow

These commands describe how the research artifacts were produced. They are unnecessary for reviewing existing results. Some training commands overwrite checkpoints. Use a separate output workspace for reruns.

1. `python reconstruct.py` and `python features.py` prepare training examples. The research scripts check the original 20-day split and sample counts. Review these assumptions before using other recordings.
2. `python -m experiments.first.train` establishes the first network and normalization scales. The experiment, controlled, context and mixed packages explore features and sampling patterns.
3. `python -m experiments.grid.train` and `python -m experiments.grid.verify` select and check deterministic models. The separate holdout command evaluates the locked model once.
4. `python -m experiments.probability.train` fits the first five configurations. The expand module fits the rest. The review module with `--all` verifies all 216 checkpoints on CPU.
5. The probability package contains validation diagnostics in `reliability.py` and offline prediction in `infer.py`. The latter writes separate train and validation estimate files using the A+ 3 × 128 checkpoint with seed 2028.

Estimates are indexed by track order and the preceding measured fix. East and north displacements are relative to that fix. Unsupported gaps remain unknown. The angular uncertainty score ranks risk and its calibration varies by context. Offline reconstruction uses future observations, which matters when designing causal skier inputs. Reserve fresh days for independent evaluation.
