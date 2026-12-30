# Research notes

[Docs home](../README.md) · [Repository README](../../README.md)

## Data quality & signals

- [Source quality audit](source-quality.md) — Processed vs. raw Slopes GPS discrepancies and non-destructive `Quality v1` masking.
- [Turn baseline](turn-baseline.md) — Phone orientation, filtering, signed curvature, and timing baselines.
- [Turn metrics](turns.md) & [Archive turn review](archive-turns.md) — Candidate turn arcs across the enriched archive.
- [Repeatability](repeatability.md) — Left vs. right turn symmetry and run-to-run variability.

## GPS reconstruction

- [Reconstruction index](reconstruction/README.md) — Full chronological sequence from mathematical baselines to probabilistic ensembles.
- [Matched mixed-sampling ablations](reconstruction/mixed-ablation.md) — 5-seed re-verification of context length (`k = 0, 1, 2`) and direct vs. residual targets under representative mixed sampling.
- [Heavy-tailed Student-t & Deep Ensemble](reconstruction/student-t.md) — Mirror equivariance, 4D multivariate Student-t NLL, calibration, and locked 3-day test results.

## Terrain, physics & autonomous skiing

- [DEM source survey](terrain.md) & [Cypress 3D environment](cypress-environment.md) — Multi-survey airborne LiDAR merge and validation.
- [Ski physics](physics.md) — Grip/drag quantile checks, 500 Hz MuJoCo point-mass vs. coupled-ski stages, and corridor benchmarks.
- [Trajectory forecasting](forecast.md) & [Free skiing (v1)](free.md) — Open-loop vs. closed-loop divergence and the initial terrain-conditioned hybrid policy.
- [GPS-assisted skier retraining](assisted-skier.md) — Measured-only (`1,530`) vs. full reconstructed (`3,718`) training arms.
- [Causal attribution, v2 BC, and KL-PPO](rl-skier.md) — Zeroed-network ablation, 35-feature 5 Hz continuous BC, and 3-seed KL-PPO in MuJoCo.
