# Deterministic reconstruction first, probabilistic reconstruction second

Decision from skier: A then B. Initial model target proposal is one missing midpoint in a 2 s span. Run `python reconstruct.py` from project root. Rebuilds train.jsonl only. Tests via `python -m unittest tests.test_reconstruct tests.test_baseline`.

Chronological ski dates split 14/3/3 before masking. Historical counts were inspected across all days. Only training days used for the following analysis. Phone data stays separate for cross-source checks. GPS columns 5 and 6 interpreted as clockwise course and m/s. Among 13,803 moving 0.8–1.2 s steps, median discrepancy of displacement heading versus endpoint mean velocity was 2.59° and median displacement speed / endpoint mean speed was 0.994. This checks consistency, not sensor independence.

Training run steps with both speeds ≥5 m/s, rounded to nearest second: 13,827 one, 9,418 two, 188 three, 16 four, 7 five, 3 six and 11 longer. Two seconds covers 97.7% of steps rounding to ≥2 s. Excludes stops, slow endpoints and gaps outside runs.

Mask all interior fixes in overlapping windows of continuous 0.8–1.2 s steps, valid bearings and speeds ≥5 m/s throughout. Every example has a day, session, run and start index. Local frame has forward and left axes aligned with initial velocity. Inputs are duration, endpoint forward and left displacement, initial speed, final forward and left velocity. Each target contains elapsed time, forward and left position and velocity. Units s, m, m/s. Use elapsed time only as query coordinate. Hidden labels are GPS estimates. Conditioning on moving interior points can bias evaluation. Synthetic gaps may differ from real ones. Do not split overlapping examples randomly.

| Gap | Windows | Straight position / heading / speed | Cubic position / heading / speed | Linear velocity heading / speed |
|---|---:|---|---|---|
| 2 s | 12649 | 0.714 m / 2.135° / 0.369 m/s | 0.344 m / 3.109° / 0.532 m/s | 1.951° / 0.205 m/s |
| 4 s | 10799 | 1.790 m / 3.632° / 0.450 m/s | 0.868 m / 2.958° / 0.438 m/s | 3.895° / 0.370 m/s |
| 6 s | 9311 | 2.915 m / 4.715° / 0.570 m/s | 1.456 m / 3.466° / 0.445 m/s | 5.217° / 0.518 m/s |

Medians over hidden fixes. Straight uses displacement/time, cubic uses the analytic derivative, linear velocity blends endpoint vectors without predicting position. Proposed first learned objective: small corrections to cubic midpoint position and linearly blended midpoint velocity. Scale residuals using training data only. Report each error separately and check kinematic consistency. Independent position and velocity estimates need not agree. No learned model trained. No subsecond recovery established.

## Feature discussion

The skier suggested slope. Training-only check via `python -m signals.slope_check`: 12,649 two-second windows have median apparent descent angle 9.95°, 5.44% flat and 0.65% uphill. This does not validate vertical accuracy. Endpoint drop over horizontal chord gives directional grade, not full terrain gradient. Proposed validation comparisons: six original features, add one endpoint grade, add neighboring velocity changes with time deltas, then combine on the same eligible examples. Use only visible fixes and never derive context from hidden rows. For the policy, terrain steepness and downhill direction in the local frame must come from a terrain surface, not future recorded positions.

To isolate feature engineering from additional information, compare the original six, six plus elevation change, and six plus elevation change plus apparent grade. The last two contain the same underlying measurements. Compare on identical validation windows. DEM research for Whistler Blackcomb and Cypress Mountain is in a separate thread.

## Matched feature comparison

Temporal context is included. Run `python features.py` after reconstruct.py. The schema defines A (six endpoints features), B (+ elevation change), C (+ descent angle), each with and without six context features. P, A, hidden, B, N are consecutive in the same run. Add time from P to A and from B to N and P and N velocity components in A's frame. Each neighbor must be 0.8–2.2 s away at ≥5 m/s with valid bearing. This is offline interpolation. Future observations would leak into a causal policy.

12,535 of 12,649 training windows qualify. The processed GPS track on 2024-03-24 includes 113.2 m/s versus 17.2 in RawGPS at the same timestamp. Set aside 44 overlapping windows where any of five speeds exceeds 45 m/s or absolute vertical rate exceeds 20 m/s. These are provisional data-quality rules including label checks, unsuitable as runtime features. Keep flagged.jsonl for review. Check apparent flat altitude stretches and processed vs raw agreement before accepting labels. Use identical eligibility for comparisons, and evaluate missing-context cases separately later.

12,491 matched examples in midpoints.jsonl with schema.json means and standard deviations from training only. Slice by variant names. Query time differs from T/2 by at most 3 ms, used to evaluate baseline. Residuals are target minus cubic position and blended velocity. Median residual norms 0.343 m and 0.580 m/s (velocity vector, not scalar speed). Proposed next decision: balance normalized position and velocity errors equally versus emphasize steering. No network trained.

## Loss and timing pilot

Proposed comparison is six input sets × two targets (direct midpoint vs correction to the same mathematical baseline). “Direct” still uses processed Slopes features. Neither arm changes data source. Use the same loss in physical units normalized by training-only RMS baseline vector errors, 0.5786 m and 1.1877 m/s. The mean of the two normalized squared vector errors gives the mathematical baseline 1.0, half from each term. Raw squared errors would give velocity 80.82% of baseline loss. Equal relative weighting is a starting choice. Largest 1% of errors contribute about 17–18% of squared error, so consider robust loss later. Check via `.venv/bin/python -m signals.check_loss`.

Synthetic benchmark only. Python 3.12 in .venv, torch 2.8.0+cu128 and numpy. Run `.venv/bin/python midpoint.py`. RTX 4050 Laptop 6 GB, 12,491 GPU-resident random rows, 2 hidden layers of 64 ReLU units, 4 outputs, fused Adam, batch 256, 3 warmup and 20 timed epochs. 6 inputs measured 0.182 s/epoch, 14 inputs 0.110. Use range as a rough estimate, not a width comparison. 100 epochs × 12 fits implies 132–219 seconds for the warm training loops, excluding startup, validation, loading and saves. No fit on ski data. Need to choose first experiment and initial output scaling before running.

## First objective agreed

Use 50% normalized squared position error and 50% normalized squared velocity-vector error. Report heading and speed separately and revisit weighting only if validation reveals a meaningful trade-off. Compare against the mathematical baseline on identical validation rows. A loss of 1 is the training baseline only.
