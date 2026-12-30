# Documentation

Technical notes, experiment logs, and dataset contracts for the ski GPS reconstruction and autonomous virtual skier project.

## Highlights

- **[GPS reconstruction overview](research/reconstruction/README.md)** — Interpolation baselines, empirical mixed masking, matched mixed-sampling ablations ([mixed-ablation.md](research/reconstruction/mixed-ablation.md)), 48-fit deterministic grid, 216-fit full-covariance Gaussian sweep, and the Student-t 5-seed ensemble ([student-t.md](research/reconstruction/student-t.md)).
- **[Cypress Mountain 1 m LiDAR environment](research/cypress-environment.md)** — Multi-survey datum alignment, canopy extraction, and terrain validation ([source survey](research/terrain.md)).
- **[MuJoCo ski physics & early forecasts](research/physics.md)** — Point-mass vs. coupled-ski dynamics, corridor trials, and open-loop vs. closed-loop drift ([forecast.md](research/forecast.md), [free.md](research/free.md)).
- **[GPS-assisted skier retraining](research/assisted-skier.md)** — Paired comparison of measured-only vs. reconstructed training windows.
- **[Causal attribution, v2 continuous BC, and MuJoCo KL-PPO](research/rl-skier.md)** — Zeroed-weight control, 35-feature continuous BC sweep, and 3-seed KL-regularized PPO results.

## Directory layout

- **[project/](project/dataset.md)** — [Source data audit](project/audit.md) and [SQLite archive contract](project/dataset.md).
- **[research/](research/README.md)** — Full index of signal, turn, reconstruction, terrain, physics, and RL notes.
- **[../skier/README.md](../skier/README.md)** — Command reference for physics, training, evaluation, and rendering.
- **[../terrain/ATTRIBUTION.md](../terrain/ATTRIBUTION.md)** — Public LiDAR and OpenStreetMap source notices and licenses.

*(Generated HTML reports, checkpoints, databases, and video renders are gitignored locally under `internal-docs/artifacts/`.)*
