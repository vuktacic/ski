# Project review · 26 December 2026

**Close the reconstruction and archive delivery phase.** The archive is ready for offline analysis. The strongest evidence for reconstruction is the additional usable history and targets. We have yet to establish the accuracy of individual turns or demonstrate that a learned skier benefits.

[Roadmap](../checklist.md) · [Window breakdown](../artifacts/dataset/v1/windows.html) · [Turn review](../artifacts/turns/v1/review.html) · [Dataset](dataset.md)

## From sensors to a dataset

1. [Source audit](audit.md). Twenty Slopes days contain 256 run records and 49,108 GPS fixes. Six separate phone runs contribute 1,571 GPS fixes. The original 110 h and 40 h estimates describe different scopes from continuous moving GPS segments. The phone was in the right trouser pocket with gravity in the acceleration signal. Fog and conservative skiing limit generalization.
2. [Sensor baseline](../research/turn-baseline.md). Smoothing reduces jitter and blurs timing. The accelerometer matched 258 GPS reversals versus 248.7 on average after random time shifts. The matching window and frequent predictions make the apparent 83% recall weak evidence. GPS reversals are a proxy. No technique classifier is justified yet.
3. [Deterministic reconstruction](../research/reconstruction/grid.md). We hid known fixes in realistic patterns and compared interpolation with learned corrections. Across 48 fits we selected B+ 2 × 128. On three held-out dates median velocity-vector error improved from 0.824 to 0.606 m/s versus polar interpolation. Median position error worsened from 0.174 to 0.277 m. These measure agreement with recorded GPS. They cannot establish centimetre-level accuracy on snow.
4. [Probabilistic reconstruction](../research/reconstruction/probability.md). Full covariance won 103 of 108 paired validation comparisons over 216 fits. The deployed A+ 3 × 128 seed 2028 covered 87.0% of validation targets in its nominal 95% joint region. Use uncertainty for ranking. The deterministic holdout scores do not transfer to this model. Fresh days are needed for independent confirmation.
5. [Assembly](dataset.md). Filled 12,431 of 25,076 Slopes gaps over 1.2 s, limited to eligible 2–3 s patterns. This added 12,617 Slopes fixes and one separate exploratory phone estimate. Longer or unsupported gaps remain visible. All 50,679 measurements remain available. [Source checks](../research/source-quality.md) found large position–velocity disagreements in processed data. Quality v1 flags exclusions in a copy, preserving both original streams. The mask retains 52,813 of 63,297 rows across both sources.

## How much can the skier actually use?

After filtering, Slopes moving time in continuous stretches of at least 12 steps rose from 5.06 to 12.64 h with estimates. The example prediction task uses five measured fixes through the decision time and eight future targets. This is an illustrative design, still open to change.

| Slopes split | All assisted windows | Five measured past fixes | All 13 measured | Added future-target windows |
|---|---:|---:|---:|---:|
| Train | 21,816 | 9,297 | 6,005 | 3,292 |
| Validation | 6,837 | 3,171 | 2,142 | 1,029 |
| Former test | 8,123 | 4,014 | 2,749 | 1,265 |
| Total | 36,776 | 16,482 | 10,896 | 5,586 |

Count each Slopes run's quality_windows with assisted=True. Keep windows where every fix in the first five is observed, then count those with all 13 observed. The difference measures the extra examples under this specific design. Overlapping windows share evidence. Restrict training to train days. Future-derived quality decisions can bias sample selection and must stay out of online features. Compare against measured-only training on the same independently measured evaluation targets.

## What the turn detector tells us about labels

[Arc results](../research/archive-turns.md). Integrating signed curvature over distance gives heading change. Each stretch of same-sign heading changes yields a candidate arc. Radius, entry and exit speed, speed loss and curvature variation describe that arc. A reversal on both sides only establishes its boundaries in the signal.

Among 12,501 bounded assisted Slopes arcs, 7,031 touch estimates, 3,227 span just one step and 3,697 change heading by less than 5°. The groups overlap. Five degrees is a descriptive check, never applied as a cutoff. The counts explain why treating every arc as a turn could train a skier to imitate GPS jitter.

## Resume here

[Review completed](../research/archive-turns.md). The skier leans toward three turns in case 1 and straight travel in case 2. Keep these as exploratory examples. No automatic grouping rule was adopted.

The [terrain survey](../research/terrain.md) makes Cypress a practical first candidate pending the skier's choice and track alignment. Terrain, 3D replay, technique classification, simulation and imitation remain open. A short trajectory baseline can use turn metrics for evaluation without requiring a discrete turn label at every instant.

## Closeout checks

At 1f074f0, 51 tests passed. Dataset verification reconciled all 262 runs and 10,266 prior estimates. Both database hashes matched the frozen manifest. Recounted saved model comparisons, arc statistics and eligible windows. No retraining or new holdout evaluation. Code is on origin/main. Private recordings, reports, notes and weights remain local and require a separate backup for recovery.
