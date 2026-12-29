# Three controlled comparisons

Before training, use the original A direct fit as reference. Primary metric is validation loss with the original 50/50 training scales. Check median position, speed, heading, velocity error and per-day loss as diagnostics. No test days or tuning.

1. A+context versus A tests whether adjacent velocities and times improve heading and overall accuracy.
2. B versus A adds elevation change. C versus B isolates the derived descent angle. This is a slope along the observed chord, not a terrain model.
3. A residual versus A direct predicts corrections to the original cubic position and Cartesian velocity blend. Keep the original baseline for comparability. Residual target scaling differs from direct target scaling.

Same day split, 12,491 training and 4,046 validation rows, optimizer, 64 × 64 hidden layers, patience 15, 100 epoch limit, seed 2026. Input width changes parameter count. One seed cannot establish robustness.

## Before reading comparisons

Skier expects context to help heading, elevation to help speed, explicit gradient to help because slope influences line choice, and residual learning to help position and potentially converge faster. Ask the skier for hypotheses before offering our own in future. B versus C tests an explicit directional angle derived from existing inputs for a two-second gap only. It cannot establish how terrain influences line choice. Use polar speed/heading plus cubic position for the main residual model and preserve Cartesian as a sensitivity check. Keep all original loss scales fixed.

## Validation results

After changing the velocity baseline, trained only A residual with polar velocity using `.venv/bin/python -m experiments.controlled.polar`. Cubic position retained. Original and new targets sum with their corresponding baselines to identical observations. Kept the loss scales fixed. Verified all six saved models on the CPU with `.venv/bin/python -m experiments.controlled.verify`. See verified.json for per-day results.

| Model | Loss | Position m | Velocity m/s | Speed m/s | Heading ° | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| Direct A | .67854 | .333 | .576 | .222 | 1.891 | 52 |
| A + context | .59770 | .339 | .501 | .215 | 1.551 | 60 |
| B elevation | .66766 | .330 | .565 | .221 | 1.871 | 52 |
| C elevation + gradient | .66066 | .328 | .576 | .225 | 1.852 | 70 |
| A residual Cartesian | .63974 | .320 | .565 | .219 | 1.842 | 70 |
| A residual polar | .65254 | .329 | .563 | .223 | 1.858 | 28 |

Errors are medians. Context reduced loss by 11.9% and heading error by 18.0% versus A. C lowered loss by 1.05% versus B on pooled validation, with losses lower on each day, but slightly worse median speed and velocity error. A polar residual lowered loss by 3.8% versus A direct, yet Cartesian residual beat it on each day. Best epoch is not itself a measure of convergence speed. The absolute best loss of one candidate per day varies. One seed, overlapping windows, no test evaluation. No evidence about actual terrain-driven line choice from the chord angle alone.

Exploratory check of time to a common validation loss below 0.70: direct A epoch 45, both residuals epoch 8. Threshold chosen after seeing results.
