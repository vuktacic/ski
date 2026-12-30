# Probabilistic reconstruction · residuals

Used the five lowest validation losses in the common 2026 screen. Only three configurations had five seeds. Run .venv/bin/python -m experiments.probability.diagnose from the root. The script checks each weighted validation loss before writing correlations.json. No test access. Matrix order is forward, left, forward velocity, left velocity or east, north, east velocity, north velocity. Pattern weights follow the grid. The 61,748 validation targets overlap. Angle bins use signed net heading change between retained endpoints, a descriptive grouping and not turn labels. Left ≥30° had 4,943 targets and right ≥30° had 5,038. Chart (`internal-docs/artifacts/reconstruction/probability/comparison.html`).

Local velocity residual correlations ranged from +0.035 to +0.059 pooled, −0.499 to −0.440 left and +0.370 to +0.432 right. Group-level dependence could include systematic mean errors. A full covariance model is worth comparing. It does not model temporal correlations across missing points.

Approved comparison. Five configurations × diagonal and full Gaussian × three common seeds. Same masks, input sets and training budget within pairs. Compare joint validation NLL, coverage and interval width by direction, position and velocity errors. Keep test dates out. Future independent recordings needed for confirmation.

[Worked example of multivariate Gaussian predictions and Cholesky factors](gaussian.md)

## Training launched · 30 fits

Run from project root with `.venv/bin/python -u -m experiments.probability.train`. Completed pairs of JSON logs and checkpoints are reused. Progress is saved in runs/progress.json after each fit. Each of seeds 2026–2028 uses A3×64, C3×64, B2×128, B3×128 and A3×128, each with diagonal and full covariance. Same initial hidden and mean weights and identity uncertainty in standardized residual units within each pair. All use the previous grid's train/validation masks and weights. No test data.

Adam 0.001, batch 256, gradient norm clipped at 10, up to 100 epochs with patience 15 on weighted validation joint NLL. Diagonal scales use softplus + 0.001. Full outputs add entries L21, L31, L32, L41, L42, L43 in that order. Factor rows scale by training residual standard deviations to recover physical units. NLL includes the Gaussian constant and change of units. The JSON nll field is the selection score, lower is better. The loss field is the earlier point estimation objective. Coverage and widths are marginal per component (forward and lateral position, forward and lateral velocity), pooled and by signed endpoint heading change. Scores use previously explored validation days.

Before training, CPU and CUDA NLL and gradients matched PyTorch MultivariateNormal. Zero off-diagonals reproduced the diagonal loss.

## Validation results

All 30 fits finished in 4 min 41 s. Run `.venv/bin/python -m experiments.probability.review` to reload each checkpoint on CPU and regenerate joint.json. All best epochs and NLLs verified. Paired results (`internal-docs/artifacts/reconstruction/probability/results.html`). Full covariance won 15/15 architecture-seed pairs. Mean joint NLL was 1.8918 vs 1.9794 for independent. The mean gain was 0.015 for gaps under 10° net heading change, 0.204 left and 0.147 right for changes of at least 30°. A+ 3 × 128 full ranked first at 1.8702, narrowly ahead of B+ 3 × 128 full at 1.8780. For A+ 3 × 128, mean of per-seed median position and velocity errors was 0.324 m and 0.514 m/s full vs 0.329 m and 0.511 m/s independent.

Joint calibration uses squared Mahalanobis distance and the four-dimensional chi-square thresholds 3.3567 and 9.4877. Full covariance averaged 50.17% and 87.99% coverage for 50% and 95% regions, independent 50.54% and 88.12%. The leading full configuration achieved 51.4% and 88.55%. Nominal 95% marginal coverage for that configuration averaged 93.51%, 94.95%, 91.05%, 92.26%. Review tail undercoverage before using probability claims in turn detection. Repeated masks and reuse of validation days for selection limit inference. No test days accessed.

## Full grid expansion

Approved remaining 31 configurations × two covariance models × three seeds. Run `.venv/bin/python -u -m experiments.probability.expand` to resume. The 186 new fits go to expanded/ with separate progress.json. The script checks hashes for the original 30 fits. Same training procedure, validation days, seeds and masks. Run `.venv/bin/python -m experiments.probability.review --all` after completion for joint_all.json. Compare mean validation NLL across three seeds, then inspect calibration separately. This expands selection on existing validation data. Independent confirmation still requires fresh days.

## Expansion complete

All 186 additional fits finished. CPU review verified all 216 checkpoints. Full covariance won 103 of 108 matched validation NLL comparisons. Lowest three-seed mean was A3x128_full at 1.8702. Original files were preserved. Use the tracked experiments.probability package for future runs.

## Calibration and transition to turn detection

The selected research checkpoint is A3x128_full_2028, the median NLL seed within the winning architecture. The interactive validation report (`internal-docs/artifacts/reconstruction/probability/reliability.html`) uses 61,748 overlapping synthetic targets on three validation days, weighted by training mask frequencies and hidden point counts. No new fits or holdout access. Rerun with python -m experiments.probability.reliability. The joint calibration curve checks levels 1–99% using the chi-square CDF for four dimensions. Solving Lz = truth − mean expresses each residual in conditional standard deviations after accounting for correlations. The four coordinates exceeded 3 in absolute value 1.37%, 0.90%, 2.40% and 2.11% of the time vs 0.27% under an ideal Gaussian. This is consistent with excess extreme errors and could also reflect biases or varying scale errors. The single checkpoint covered 47.7% and 87.0% at nominal 50% and 95%. Earlier 51.4% and 88.55% were three-seed averages.

Project the velocity covariance onto the direction perpendicular to predicted travel and divide the resulting standard deviation by predicted speed. This first-order angular scale ranks risk. In equal-weight fifths, absolute heading error averaged 1.04°, 1.60°, 2.11°, 2.92°, 3.84°. Overall 1.34% of errors exceeded 10°. Top risk fifth captured 67.4% of these vs 30.1% for net heading change or 24.3% for duration. This is a diagnostic threshold, not a turn label. Ranking within sharp rightward gaps captured 44.5% vs 51.8% using heading change. Keep the continuous score. Avoid hard exclusions, especially during turns. Validation masks come from dense sections and may differ from actual gaps.

For two-second gaps only, a signed local extremum is a sign change between the wrapped incoming and outgoing heading changes. Both must exceed the exploratory swing threshold. Same-direction matches gave precision/recall of 76.6/63.1% at 0°, 84.3/55.7% at 2°, and 87.5/39.6% at 5°. A monotonic heading interpolation cannot recover a hidden extremum. Physical edge changes are unlabelled.

Run python -m experiments.probability.infer for train_estimates.jsonl and validation_estimates.jsonl. Match track_index to zero-based order of masking.tracks(part) with the same exports, after_index to the preceding measured fix. Position offsets refer to that fix. No inferred rows feed other predictions. Training produced 8,060 estimates in 7,949 gaps and validation 2,206 in 2,160 gaps. Other gaps remain unknown. These are pointwise predictions, not sampled paths. Treat training estimates as in-sample. Next compare observed-only and assisted turn candidates using persistence and signed heading change, then inspect disagreements with the skier.
