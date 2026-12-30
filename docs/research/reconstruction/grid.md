# Deterministic reconstruction · reduced grid

Plan before scoring, Dec 26. Stage one uses seed 2026 for 1/2/3 hidden layers × 16/32/64/128 ReLU units × A+ (13 inputs), B+ (+ endpoint elevation change), C+ (+ explicit descent angle as well). Stage two repeats the three lowest validation losses with seeds 2027–2030. Rank configurations by mean best validation loss across all five seeds, ties by smaller network then name. Use the median validation seed of the winner for one final test against fixed mathematical baselines. No model tuning based on test scores.

Fixed mixed masks, nearest context pair, residuals on cubic position + Cartesian velocity, original 50/50 normalized objective, Adam 0.001, batch size 256, patience 15, max 100 epochs. Validation weights for each interval triple are its training frequency times the number of missing points. Same synthetic masks and row order per seed. Best checkpoint for each fit. Save all runs, learning curves, per-pattern metrics, loss, timing and selection record. Hold test days back until winner is locked.

## Reproduction

Use the project's .venv from the repository root. The training module is experiments.grid.train. It resumes saved run records in this directory. Each run has a .pt checkpoint and .json validation log with loss curves and all 15 masking patterns. Inputs are normalized using weighted training means and standard deviations. The first 13 features follow the mixed model. B+ adds B altitude minus A altitude. C+ adds atan2 of the negative elevation change and horizontal endpoint displacement. Neither added feature uses hidden altitude. The motion-only 2 × 64 control repeated the previous checkpoint exactly, including epoch 63 and all learned weights.

For each seed, the pool supplies 7,949 gap windows (8,060 missing points) per epoch sampled without replacement within each pattern. Adam 0.001, 256 targets per batch. The loss is 0.5 times the sum of squared position and velocity-vector errors after normalization by their original training baseline RMS scales. Epoch selection uses the lowest weighted validation loss. The curves record training loss during updates and validation loss at the end of each epoch. Positions are in metres. Velocity and speed are in m/s. Heading is in degrees.

Use the verify module to reload saved checkpoints. The holdout module accepts only a verified, locked checkpoint and refuses to overwrite test.json. The report module regenerates runs.csv and report.html from these files. The table aggregates errors using the same training-derived pattern weights on each split. The overall median is a weighted quantile of all errors, not an average of per-pattern medians. The validation-selected network is compared with cubic position plus Cartesian or polar velocity interpolation. All estimates target hidden recorded GPS, which may include sensor and processing errors. Many masks reuse portions of the same track. The three held-out dates are the units of temporal generalization here.

The first stage screens one initialization per configuration. The second-stage mean includes this screening seed. The gap between top models needs to be interpreted in the context of their seed variability. None of these fits use phone recordings or terrain rasters.

## Results · Dec 26

All 48 fits ran sequentially on the RTX 4050 Laptop GPU, 304.74 seconds summed fit time. The GPU processes examples in parallel. Concurrent fits are possible, with throughput gains still unmeasured. All checkpoints reproduced their validation scores on CPU. The inference API passed spot checks on three interval patterns.

A+ 3 × 64 ranked first on seed 2026. Across five seeds B+ 2 × 128 led (0.6100 ± 0.0093 sample SD), then C+ 3 × 64 (0.6143 ± 0.0094), then A+ 3 × 64 (0.6158 ± 0.0059). These differences are small relative to variation across seeds. The B+ finalist also changes architecture. The results leave the independent effect of slope unresolved. The selected median seed was 2027, epoch 50 of 65, 18,948 parameters. Validation flattened as training loss continued to fall, which illustrates why we kept the best epoch.

The locked checkpoint beat both baselines on combined loss on each of March 28, April 4 and April 18, 2026. These test dates are now used. Pooled loss fell 41.4% versus polar interpolation (1.1855 to 0.6951). Median velocity-vector error fell from 0.824 to 0.606 m/s, speed error from 0.242 to 0.217 m/s and heading error from 2.700° to 1.872°. Median position error rose from 0.174 to 0.277 m and 90th percentile from 0.547 to 0.752 m. RMS position worsened from 0.358 to 0.462 m while RMS velocity improved from 1.674 to 1.030 m/s. The normalized squared velocity gain outweighed the position penalty. Keep cubic position as a benchmark. A hybrid would require fresh evaluation, including whether the estimated velocity agrees with the path. No raw fixes were modified.

Open interactive results (`internal-docs/artifacts/reconstruction/grid/report.html`) or all validation runs (`internal-docs/artifacts/reconstruction/grid/runs.csv`). Load with `from masking import load_reconstructor` and `predict = load_reconstructor("internal-docs/artifacts/reconstruction/grid/B2x128_2027.pt")` from the project root. Pass four retained fixes in chronological order to predict, with the gap between the middle pair.

## Decision after review

The skier considers the current median position error acceptable for mountain-scale work. Combining outputs independently risks disagreement between a reconstructed path and its velocity. Defer further position tuning. For probabilistic reconstruction, first decide what uncertainty needs to capture for turn recognition. In the 2–3–2 second pattern, median absolute heading error was 2.73° and the 90th percentile was 8.64°. These are population summaries relative to hidden GPS fixes. They cannot quantify confidence in a particular turn. Start with a simple reference interval by gap pattern on development data and plan independent calibration checks before fitting a new model.

## Probabilistic reconstruction · covariance

Interactive velocity error example (`internal-docs/artifacts/reconstruction/grid/covariance.html`). For northeast travel, speed uncertainty produces same-sign east and north errors, while small heading errors give opposite signs. Compare residuals in the actual local coordinate frame before choosing a covariance model. Dependence between timestamps is a separate issue for sampling trajectories.
