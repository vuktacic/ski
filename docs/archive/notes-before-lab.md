# Ski project notebook · 2026-12-25

## Goals and working agreement

Identify individual turns, estimate horizontal radius, entry/exit velocity, speed change and consistency, and investigate technique classification. Replay runs on interactive 3D terrain. Eventually learn a skier policy conditioned on terrain, motion history and heading to imitate personal line choice and rhythm on unseen virtual slopes.

This is hands-on ML education. Codex handles implementation and boilerplate. Discuss formulation, preprocessing, features, model choice, objectives, evaluation and interpretation together before locking decisions in. Understand signals and establish baselines before training. No model trained yet.

Start from calculus and mechanics. AP Calculus 97, exam 5/5, Math 100 differentiation, Physics 170. Comfortable with dot products, familiar with perpendicular direction of cross products and solving systems via RREF. Explain linear algebra geometrically, introduce statistics and ML concepts as needed.

## Recording context

- Across both sources the phone was secured in a pants pocket, top facing down with some forward tilt from the leg. Axes rotate with the thigh. Phone compass direction and GPS direction of travel are distinct. Total acceleration includes gravity and leg motion. Start by inspecting magnitude and individual axes.
- Six Dec 25 runs were conservative in dense fog with roughly 10–15 m visibility. Treat as one condition. Avoid extrapolating cadence or technique to all historical days.
- Slopes audit, 21 sessions across 20 dates, 108.93 h elapsed, 256 runs totaling 40.17 h. Median GPS interval 2 s. Gaps ≥5 s account for 19.17 h within runs, including 10.03 h with both endpoints below 2 m/s. Speed column interpretation provisional. Exploratory filter yields 668 stretches totaling 5.12 h with ≥12 s of 0.8–1.2 s steps and endpoint speeds ≥5 m/s.
- Android, 28.6 min of acceleration spans including stops, 107,280 samples at ~62.5 Hz. Magnetometer and compass, no gyro stream. LocationGps has 1,553 of 1,565 intervals within 0.8–1.2 s. Run 6 includes a 40 s gap. Avoid merging duplicate location providers.

## Next decisions

Inspect one run and manually mark clear turns and ambiguous intervals before looking at detector output. Decide whether to target trajectory reversals in turning direction or physical edge changes. GPS supports the former more directly. Candidate baseline uses wrapped differences of GPS bearing divided by elapsed time, then segments sustained left/right rotation. Horizontal radius ≈ speed / absolute angular rate in radians per second, unstable near zero. Compare event precision, recall and timing with one-to-one matching at an agreed tolerance. Keep whole runs and eventually days separate for evaluation. Treat technique labels as an open question.

## Gap experiment

Run `python -m internal-docs.gaps` from the project root. Slide a window over all six LocationGps tracks, retain only its endpoints as inputs, predict every interior fix. Require consecutive original steps of 0.8–1.2 s and both endpoint speeds ≥5 m/s. Compare straight interpolation with a cubic Hermite curve matching endpoint positions and velocity vectors from speed and bearing. Use actual elapsed times and local horizontal coordinates.

| Endpoint spacing | Predictions | Median straight error | Median cubic error |
|---|---:|---:|---:|
| 2 s | 972 | 0.81 m | 0.35 m |
| 4 s | 2862 | 2.01 m | 0.93 m |
| 6 s | 4695 | 2.94 m | 1.63 m |

Overlapping windows reuse fixes. Errors measure agreement with GPS, which may itself be filtered, not physical accuracy. No validation of hidden turns, subsecond motion or transfer to Slopes. Both endpoints are available only for offline reconstruction. Preserve raw fixes, mark inferred values and gap lengths, and never use interpolated turns as ground truth. Next test on dense Slopes segments after validating column semantics. Measure lost and invented turns versus gap length. Compare with leaving gaps unknown. Consider a learned estimator only if it improves held-out performance using inputs available in Slopes.

## Sensor convention confirmed by skier

TotalAcceleration includes gravity. Expect a stationary magnitude near 9.81 m/s² (1 g). Subtracting 9.81 from the magnitude does not recover the linear acceleration vector. Use magnitude as context only, with no assumption that spikes mark turn boundaries.
