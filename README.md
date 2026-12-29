# Ski

Offline tools for studying ski turns, reconstructing sparse GPS tracks and preparing for terrain-conditioned imitation learning. The dataset package assembles recorded and reconstructed GPS into a private SQLite database.

## Getting started

Use Python 3.12 and PyTorch (tested with 2.8.0). Training requires CUDA. Run commands from the repository root. Unit tests use synthetic inputs and require neither a GPU nor recordings.

```sh
python -m unittest discover
```

Keep recording ZIPs under `data/`. Documentation, project decisions, research notes and portfolio summaries live under `docs/` (start with `docs/README.md` and `docs/checklist.md`). Large local outputs—split manifests, checkpoints, estimates, renders and generated reports—live under `internal-docs/artifacts/` (gitignored alongside `data/`). Shared local paths are defined in `local_paths.py`.

## Repository map

| Location | Responsibility |
| --- | --- |
| `audit.py`, `sensor_audit.py` | Read Slopes and Android exports |
| `reconstruct.py`, `features.py`, `masking.py` | Coordinate transforms, mathematical interpolation, dataset splits and artificial gaps |
| `baseline.py`, `midpoint.py` | Phone acceleration baseline and shared neural network utilities |
| `signals/` | Phone labs, descriptive signal analysis and candidate turn metrics |
| `experiments/` | Training, verification and evaluation scripts by research question |
| `terrain/` | Measured mountain terrain: download, build, export and render |
| `dataset/` | Build, verify, load and review the enriched archive |
| `docs/` | Project decisions, research notes, roadmap, and portfolio writeup materials |
| `tests/` | Unit tests for shared code, signals and experiments |

## Enriched archive

From the repository root, use the original exports, frozen split, selected Gaussian checkpoint and prior train/validation estimates. The build runs inference on all splits, compares the previous estimates and checks database integrity before replacing the local database. No training is involved.

```sh
python -m dataset.build
python -m dataset.verify
python -m dataset.report
```

Outputs live in `internal-docs/artifacts/dataset/`. Open `review.html` for the path, speed and heading explorer. Query `ski.sqlite` with the standard library. The run manifest retains empty runs. Time is Unix seconds for Slopes and elapsed seconds for phone recordings. Coordinates are latitude and longitude in degrees. Derived positions use local east/north offsets relative to the preceding observation. Estimated altitude is null.

```python
from dataset.loader import connect, windows, policy_history

with connect() as db:
    run = db.execute("SELECT run_id FROM runs WHERE split='train' ORDER BY source_count DESC LIMIT 1").fetchone()
    clip = next(windows(db, run['run_id'], size=13, assisted=True))
    history = policy_history(db, run['run_id'], clip[4]['time_s'], size=5)
```

The default loader uses only recorded fixes. Assisted windows can use future observations and are intended for offline analysis. A policy history returns None when contiguous observed context is unavailable. Check the observed flag before using any target. Duplicate timestamps and unresolved gaps split windows. Coverage counts use 0.8–1.2 s steps, valid compass bearings and 5–45 m/s speeds. These checks measure continuity only. Use the consistency report to inspect physical discrepancies before choosing training data.

## Mountain terrain

`terrain/` builds a 5 × 5 km environment of Cypress Mountain from public airborne lidar: a 1 m elevation raster, tree positions and heights, GLB meshes, and a rendered flyover. It is separate from the ski data. Sources, required notices, accuracy and limits are in `terrain/ATTRIBUTION.md`.

It needs its own Python 3.11 environment because of Blender's `bpy`. Encoding the video also needs `ffmpeg` and the Liberation fonts. Downloads take about 15 GB in `~/.cache/ski-terrain/cypress`. Allow about 3 GB of memory. Rendering needs an NVIDIA GPU.

```sh
uv venv --python 3.11 ~/.cache/ski-terrain/env
uv pip install --python ~/.cache/ski-terrain/env/bin/python -r terrain/requirements.txt
source ~/.cache/ski-terrain/env/bin/activate

python -m terrain.fetch                    # download and verify hashes
python -m terrain.ground mv2022            # grid each survey
python -m terrain.ground ws2024
python -m terrain.ground mv2022cls surface
python -m terrain.ground ws2024 surface
python -m terrain.build                    # align, convert datums, merge, report
python -m terrain.trees
python -m terrain.mesh                     # GLB at 4, 8 and 16 m
python -m terrain.scene build              # Blender scene
python -m terrain.scene still              # 1080p views
python -m terrain.scene frames 0 9999 1    # flyover, resumable
python -m terrain.film overview bowl strachan
python -m terrain.film                     # label and encode flyover.mp4
```

Outputs go to `internal-docs/artifacts/terrain/cypress/environment/`. Gaps in the surveys stay open: heights there are NaN and the meshes have holes. To use the ground in other code:

```python
from terrain.surface import Terrain

ground = Terrain.load()
ground.height(495, 1409)          # metres; x east, y north of the local origin
z, first, last = ground.patch(300, 1200, 428, 1328)  # south row first, refuses gaps
```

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

## Quality v1 and archive turn review

After dataset assembly, run `python -m dataset.inspect_quality` for a preview and `python -m dataset.quality` once to freeze a separate annotated copy. The freeze refuses to overwrite an existing version. Open it with `connect(FROZEN)` using `FROZEN` from `dataset.quality`. Use `quality_windows` for filtered offline windows. The original loader defaults to the unfiltered database.

Run `python -m signals.archive` to verify the frozen hash and export `review.html`, `runs.csv` and `arcs.csv` under `internal-docs/artifacts/turns/v1/`. Choose a day and run, then toggle estimated fixes to compare nearby candidates. The report retains runs with zero candidates. Arc indices first and last are inclusive sequence numbers in the frozen database. Time is relative to the first fix in the run. Review-only flags remain attached. No training or reconstruction runs during turn export.
