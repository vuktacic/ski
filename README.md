# Ski

Offline GPS reconstruction, measured 1 m LiDAR mountain terrain, 500 Hz MuJoCo ski physics, and reinforcement-learned autonomous skiing on Cypress Mountain from personal pocket GPS recordings.

## Overview

This repository contains the end-to-end research codebase behind two companion writeups:

1. **Temporal super-resolution for sparse ski GPS (`experiments/`, `dataset/`, `signals/`)** — Reconstructs missing 1 Hz positions and velocity vectors inside 2–3 s Slopes GPS gaps using empirical 15-pattern mixed masking, cubic Hermite + polar baselines, full-covariance multivariate Gaussian MLPs (used to build the enriched archive), and a heavy-tailed mirror-equivariant Student-t 5-seed ensemble.
2. **Autonomous virtual skier on Cypress Mountain (`terrain/`, `skier/`)** — Merges three public airborne LiDAR surveys into a 5 × 5 km 1 m terrain and canopy model, simulates a coupled ski pair + torso lean hinge at 500 Hz in MuJoCo, trains a 5 Hz continuous behavioural-cloning policy with 35 skier-centric terrain features, fine-tunes it with KL-regularized PPO on training-date launches only, and renders 1080p60 descents and flyovers.

### Summary of verified results

- **GPS reconstruction (3 held-out test days, 77,727 weighted queries):**
  - Archive Gaussian model (`A3x128_full_2028`, 36,622 params): `1.805°` median heading error (vs `2.700°` polar interpolation), `0.591 m/s` velocity vector error (vs `0.824 m/s`), `0.282 m` position (vs `0.174 m` cubic Hermite); top-risk quintile captures `70.9%` of heading errors `> 10°`. Expanded continuous 1 Hz coverage from **5.06 h to 12.64 h** and Cypress training windows from **1,530 to 3,718**.
  - Standalone Student-t 5-seed ensemble (`09_kin_d2w128_ens5`): `1.657°` median heading, `0.553 m/s` velocity, `96.3%` empirical 95% joint coverage (up from `87.5%`), and `80.5%` top-quintile capture of `> 10°` heading errors.
- **Autonomous skier on Cypress Mountain (104 frozen 30 s validation trials + 24 full-mountain launches):**
  - Causal attribution control (zeroed v1 weights + scripted terrain screening & 6 m guard): `76/104` clear, `7/12` Black Mountain. Stripping assistance dropped the original v1 network to `19/104` clear.
  - Upgraded 5 Hz continuous BC (`bc_v2_h1`, 35 features + mirror augmentation, no terrain screening): `56/104` unassisted clear (`104/104` complete).
  - KL-regularized PPO (`ppo_v2_kl001_s2028`, 6,852-param actor): `76/104` unassisted clear (`78.7 ± 4.6` across 3 seeds vs `77.3 ± 15.1` without KL), **`92/104` clear** with a light 4 m safety backup (**4.4%** override rate), and **8/8** viable zero-flag Black Mountain descents (0/12 zero-flag on Mount Strachan due to narrow tree passages).

## Quick start

Use Python 3.12 and PyTorch (CUDA required for training; MuJoCo for physics). Unit tests use synthetic inputs and require neither a GPU nor private GPS exports:

```sh
python -m unittest discover
```

Raw GPS recordings (`data/`) and large local outputs (`internal-docs/artifacts/`: checkpoints, SQLite databases, terrain rasters, renders) are gitignored. Shared local paths are configured in [local_paths.py](local_paths.py).

## Repository map

| Location | Responsibility |
| --- | --- |
| `audit.py`, `sensor_audit.py` | Read Slopes and Android sensor exports |
| `reconstruct.py`, `features.py`, `masking.py` | Coordinate transforms, cubic Hermite & polar interpolation, day splits, empirical mixed masking |
| `baseline.py`, `midpoint.py` | Phone acceleration baseline and shared MLP utilities |
| `signals/` | Signal diagnostics, curvature baselines, and archive turn metrics |
| `experiments/` | GPS reconstruction ablations (`first`, `controlled`, `context`, `mixed`, `grid`, `probability`, `student_t`) |
| `dataset/` | Enriched SQLite archive build, verification, quality freeze (`Quality v1`), and loader |
| `terrain/` | 5 × 5 km Cypress Mountain 1 m LiDAR fetch, alignment, tree detection, meshes, and golden-hour cinema renderer |
| `skier/` | 500 Hz MuJoCo ski physics, corridor tests, BC (`v1` / `v2`), causal ablations, KL-PPO, and descent tracing |
| `docs/` | Research notes, experiment records, and dataset contracts ([start here](docs/README.md)) |
| `tests/` | Unit tests for reconstruction, signals, terrain, physics, policies, PPO, and renderer |

## Key workflows

### 1. Enriched GPS archive & Quality v1

```sh
python -m dataset.build
python -m dataset.verify
python -m dataset.report
python -m dataset.quality
```

Outputs are written to `internal-docs/artifacts/dataset/`. Estimated rows remain flagged (`observed = 0`), never feed other estimates recursively, and leave estimated altitude `null`.

```python
from dataset.loader import connect, windows, policy_history

with connect() as db:
    run = db.execute("SELECT run_id FROM runs WHERE split='train' ORDER BY source_count DESC LIMIT 1").fetchone()
    clip = next(windows(db, run["run_id"], size=13, assisted=True))
    history = policy_history(db, run["run_id"], clip[4]["time_s"], size=5)
```

### 2. GPS reconstruction experiments

- Matched mixed-sampling ablations (context length `k = 0, 1, 2` and direct vs. residual): `python -m experiments.mixed.ablation`
- 48-fit deterministic sweep & holdout: `python -m experiments.grid.train` / `verify` / `holdout`
- 216-fit full-covariance Gaussian grid & calibration: `python -m experiments.probability.train` / `expand` / `reliability` / `infer`
- Heavy-tailed mirror-equivariant Student-t ensemble: `python -m experiments.student_t.train` / `phase2` / `holdout`

### 3. Cypress Mountain 1 m LiDAR terrain

`terrain/` builds a 5 × 5 km Cypress Mountain model (1 m bare-earth elevation, 260,753 tree tops, GLB meshes, and Blender/OpenGL renders). Sources, datum shifts, accuracy, and required notices are documented in [terrain/ATTRIBUTION.md](terrain/ATTRIBUTION.md).

```sh
python -m terrain.fetch
python -m terrain.ground mv2022 && python -m terrain.ground ws2024
python -m terrain.ground mv2022cls surface && python -m terrain.ground ws2024 surface
python -m terrain.build
python -m terrain.trees
```

### 4. MuJoCo skier, RL, and cinematic rendering

See [skier/README.md](skier/README.md) for the full command reference covering physics validation, attribution ablations (`skier.ablation`), continuous BC (`skier.bc_sweep`), KL-PPO (`skier.rl`), descent tracing (`skier.policy_trace`), and golden-hour rendering (`terrain.cinema`).

## Attribution

Terrain models contain information licensed under the Open Government Licence – Metro Vancouver and the Open Government Licence – Canada, and trail geometry from OpenStreetMap contributors (ODbL). See [terrain/ATTRIBUTION.md](terrain/ATTRIBUTION.md) for full source notices and licenses.
