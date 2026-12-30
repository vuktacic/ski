# Accelerometer baseline v1

## Settings recorded before scoring

Use only phone Z to predict. With the observed 62.5 Hz sampling rate, take a centered 63-sample mean, then difference means 32 samples apart and timestamp at their midpoint. Require an absolute local peak ≥1 m/s³ (a change of roughly 0.5 m/s² over half a second). Keep the strongest peak first and suppress others within 1 s, half a typical short arc in the labeled clip. No forced alternation. These are starting choices for discussion, not tuned values.

Use GPS only for evaluation. Pool all six exploratory runs. Keep continuous stretches of at least seven fixes, all speeds ≥5 m/s, all steps 0.8–1.2 s. Score between the second and penultimate fixes inclusive so each reference has two neighbors. Mark each sign change of wrapped GPS bearing increments, as in Run 3. No minimum angle yet. Count at most one prediction per reference and vice versa within ±0.75 s. Maximize matches then minimize total absolute timing error. Report pooled precision, recall and median absolute error among matches. This excludes stops and does not measure false alarms while stopped.

Sanity check against accidental alignment by circularly shifting the predictions within each scored stretch by random offsets, preserving count and spacing. Average 200 trials with seed 42. No model training or tuning.

## First run, settings unchanged

| Run | Predictions | GPS reversals | Matched |
|---|---:|---:|---:|
| 1 | 125 | 71 | 55 |
| 2 | 100 | 53 | 44 |
| 3 | 105 | 58 | 52 |
| 4 | 94 | 48 | 34 |
| 5 | 88 | 44 | 37 |
| 6 | 95 | 37 | 36 |
| Total | 607 | 311 | 258 |

959 s scored. Precision 42.5%, recall 83.0%, 349 unmatched predictions, 53 missed GPS references. Median absolute error 0.312 s and signed median −0.044 s among matches. The 200 random shifts yielded 248.7 matches on average (range 236–262). High recall alone is weak evidence given the density of predictions and the matching window. This control is descriptive, not a significance test.

Follow-up diagnostic after scoring: higher Z on left arcs suggests positive slope entering a left turn and negative entering a right turn. Of the 258 timing matches, sign agreed for 105/122 entering left and 116/136 entering right (221/258, 85.7%). No direction was used in pairing. This conditional number excludes unmatched predictions and cannot establish standalone accuracy. Inspect extra peaks and GPS ambiguity before tuning. Candidate next experiment: require alternating directions, retaining the strongest candidate in a same-direction sequence. This could lose true transitions after a missed turn.

Run `python baseline.py`, `python -m unittest tests.test_baseline` and `python -m signals.direction_check` from the repo root.

## Threshold and spacing sweep

User proposed testing ranges. Reproduce with `python -m signals.sweep`. Interactive results (`internal-docs/artifacts/signals/sweep.html`) vary one setting at a time. joint.json contains [threshold, spacing, predictions, matches, references] ranked by F1. Same six exploratory runs and labels. At spacing 1 s, raising magnitude from 1 to 2 m/s³ changes matches from 258 to 154, extras from 349 to 149, precision 42.5% to 50.8%, recall 83.0% to 49.5%. Shifted mean matches drop from 248.69 to 131.24.

The 11 × 11 grid from 0.5 to 3 in steps of 0.25 gave best in-sample F1 56.36% at 0.5 m/s³ and 1.25 s versus baseline 56.21%. Its 246 matches fall below the 250.62 shifted average. Retain v1. No held-out improvement demonstrated. Next inspect extra peaks, then test a sustained-change rule or alternation separately. Compare direction and timing jointly as a diagnostic.

## Algorithm comparison · plan before scoring

Compare the original signed slope peaks to detecting transitions between sustained levels of phone Z. Use a 1 s centered mean minus a 5 s centered mean (roughly one full cycle in the first clip). Label positive as left and negative as right. Keep crossings only if the new side lasts 0.25 s, timestamp at crossing. No GPS in detection. Binary states are a simplifying assumption, including during straight skiing. Keep original GPS segments, references, tolerance and timing-first pairing. Also count a stricter match when the predicted new direction agrees with GPS after a timing match. Randomly rotate events with direction together inside each stretch, 200 trials, seed 42. This is an exploratory comparison on reused data.

## Algorithm comparison · results

Run `python -m signals.compare_algorithms`. At 62.5 Hz the local and background means use 63 and 313 samples. Both are centered, so this is offline. Ignore short sign excursions and report only changes between confirmed sides.

| Measure | Slope peaks | Sustained levels |
|---|---:|---:|
| Predictions | 607 | 417 |
| Timing matches of 311 | 258 | 230 |
| Timing precision | 42.5% | 55.2% |
| Timing recall | 83.0% | 74.0% |
| Median absolute error of timing matches | 0.312 s | 0.337 s |
| Timing F1 / shifted mean | 56.2% / 54.2% | 63.2% / 51.0% |
| Matches also agreeing on direction | 221 | 215 |
| Timing + direction F1 / shifted mean | 48.1% / 26.8% | 59.1% / 25.4% |

Sustained levels improved both F1 scores in each run. Timing recall declined. The higher score does not prove the crossings are physical ski edge changes. The 5 s moving mean can absorb long turns and impose crossings on straight sections. The comparison changes several rules together, so it does not isolate the effect of one parameter. Next inspect disagreement clips and decide how to label straight travel, small corrections and uncertain GPS. Keep peaks as a benchmark.

## Working turn boundary from the skier

The skier describes a transition as the centre of curvature switching sides of the path. For the horizontal GPS track, use signed curvature, κ = dθ/ds, where θ is travel direction in radians measured counterclockwise from east and s is horizontal distance travelled. Positive means left and negative means right. Compass bearings increase clockwise, so negate wrapped bearing increments. Radius magnitude is 1/|κ| and grows without bound as κ approaches zero. A near-zero value alone does not establish a reversal. A straight interval between opposite arcs can be represented by a transition window. Whether two same-direction arcs separated by a traverse are distinct turns remains open. Treat the GPS path as a proxy for ski motion.

The skier tentatively counts left → five-second straight traverse → left as two turns. A sign-change-only detector would merge them, including the traverse in turn duration and arc length. Keep the possibility of a straight state open. Five seconds was illustrative, not a threshold. Review actual clips before choosing a rule.

## Run 2 signed curvature

Run `python -m signals.curvature` for the linked path and curvature chart (`internal-docs/artifacts/signals/curvature.html`). Measured phone GPS only. Local east/north path comes from positions. Colour and bars use wrapped compass bearing differences, positive left, divided by average endpoint speed times actual elapsed time. Radius is an interval estimate in horizontal projection. The plotted seconds are rounded. The continuous moving excerpt covers 30–182 s. No smoothing or reconstruction.

60–72 s shows twelve leftward increments, 185.65° total over 133.53 m. The earlier 72–92 s clip shows seven internal sign changes matching the previously marked bearing extrema. This reuses the same GPS signal. At 104–106 s the phone records a 3.13° rightward change during a longer leftward sweep. Endpoint bearing accuracy estimates are 7.4° and 5.3°. This makes the reversal ambiguous. Compare cumulative swing and persistence before treating sign changes as individual turns.

## Skier proposal · integrate curvature over distance

Sum κ Δs over each same-sign arc to measure its signed heading swing. This is exactly the sum of wrapped heading increments with our finite difference definition. Run 2 from 100–109 s gives +21.09°, −3.13°, +17.92°. Keep the small opposing arc as tentative evidence. Across 72–92 s the net is only +0.94° while absolute swings sum to 213.66°. Integrating across multiple turns loses the individual swings. Absolute sums include jitter.
