# Enriched GPS dataset · version 1

Explorer (`internal-docs/artifacts/dataset/review.html`) · SQLite (`internal-docs/artifacts/dataset/ski.sqlite`) · Run manifest (`internal-docs/artifacts/dataset/runs.csv`) · [Loader and commands](../../README.md#enriched-archive)

The frozen A3x128_full_2028 model processed all 262 runs. Only 252 had eligible gaps, including one exploratory phone run. No retraining or tuning. The three former test days are included for inference and retain their split label. The six phone runs remain exploratory. This is a GPS dataset. Motion sensor streams remain in the phone archives.

| Split | Runs | Recorded | Estimated |
| --- | ---: | ---: | ---: |
| Train | 176 | 31,838 | 8,060 |
| Validation | 38 | 8,282 | 2,206 |
| Test | 42 | 8,988 | 2,351 |
| Phone | 6 | 1,571 | 1 |
| Total | 262 | 50,679 | 12,618 |

## Contract and verification

Use runs.run_id for joins, including empty runs. Slopes keys combine source, session identifier and run ordinal. Phone identifiers include the recording timestamp. The fixes table orders rows by seq within run. The observations view reproduces original indices and parsed GPS payloads. Time is Unix seconds for Slopes or elapsed for Android. The 44 equal-time pairs remain visible. Use native altitude only within its source reference. Inferred altitude is null. Velocity is east and north in m/s. Compass bearings are clockwise from north. Inferred lat/lon use the inverse of the local displacement approximation. Each inserted row references two bracketing source indices. The network also used the preceding and following observations, never other estimates. heading_risk_deg is a first-order angular scale. It is not calibrated confidence.

The intervals table records every original adjacent pair. Native, short and duplicate intervals receive no predictions. Gap statuses describe filled, missing edge context, unsupported pattern or failed quality checks. Metadata holds hashes for the archives, split and checkpoint. Verification reconciled every observation, within-run bracket, time and gap count, all 10,266 earlier estimates and SQLite integrity. Source files remain unchanged.

## Coverage and limitations

Split and resort coverage (`internal-docs/artifacts/dataset/coverage.csv`) · Gap outcomes (`internal-docs/artifacts/dataset/gaps.csv`) · Displacement checks (`internal-docs/artifacts/dataset/consistency.csv`) · Example window (`internal-docs/artifacts/dataset/window.json`)

12,431 of 25,076 Slopes gaps over 1.2 s were filled, including 12,245 near 2 s and 186 near 3 s. No longer gaps were filled. Of the 12,645 remaining gaps, 497 lacked edge context, 6,945 had unsupported sampling and 5,203 failed quality checks. Phone recordings differ from Slopes in timing and quality assumptions. Only phone Run 2 qualified at 11.90 s. Keep this estimate separate from validated evidence.

Continuity requires 0.8–1.2 s steps with valid bearings and endpoint speeds of 5–45 m/s. Slopes moving time at that cadence rose from 6.54 to 13.42 hours. Time in uninterrupted stretches of 12 or more such steps rose from 5.10 to 12.88 hours. Overlapping 13-fix windows rose from 10,965 to 37,771. These are opportunities for analysis, not independent training samples. The sample window uses five observed past fixes and eight separately marked offline future targets. The policy loader never includes reconstructed rows. Future-conditioned labels still need independent evaluation.

## Review before imitation

The explorer was checked in both modes across all 262 runs. Bend and Straight show short inferred sections. Stop shows a long unfilled gap. Mismatch opens Whistler Blackcomb on March 24, 2024, run 10 near 326 s. The displacement differs from average endpoint velocity times elapsed time by 33.2 m over one second. A 24.4 m discrepancy exists on an entirely observed step of the same run. No automatic correction was made. The subsequent [quality v1 mask](../research/archive-turns.md) excludes severe mismatches from offline windows.

Median and 95th percentile mismatches were 0.73 and 3.05 m on measured pairs, and 0.58 and 2.89 m on steps involving estimates. The groups differ in eligibility and difficulty. Internal consistency does not measure true position error. [Archive turn detection](../research/archive-turns.md) is complete. Policy training remains open.

## Source quality audit

Matched comparison (`internal-docs/artifacts/dataset/source-check.html`). Read-only diagnostic on adjacent measured Slopes fixes. Compare position change divided by actual elapsed seconds with the average of the two bearing-derived velocity vectors. The norm of the difference is m/s, while consistency.csv records the corresponding distance in metres. For 0.8–1.2 s intervals with both speeds 5–45 m/s and bearings in [0,360), 151 of 23,527 processed steps exceeded an exploratory 10 m/s threshold across 10 runs. Require identical timestamps unique within the processed run and raw session, plus the same validity checks on RawGPS. For 21,679 paired steps, 145 processed and 3 raw exceeded 10 m/s. Of those 145 processed outliers, 125 had raw mismatch below 3 m/s. At Whistler run 10 near 325 s, processed positions go north while the recorded bearing points south. Raw positions and bearings agree on northward motion. Internal agreement alone cannot certify location accuracy. No source changes made. Compare contiguous blocks and check boundaries before any substitution. Recompute affected estimates using all four context fixes. Avoid selecting rules on test days.

[Full processed vs raw audit](../research/source-quality.md) includes millisecond alignment, boundary checks and exposure counts.
