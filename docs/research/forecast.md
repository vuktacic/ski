# First trajectory baselines

Chart (`internal-docs/artifacts/forecast/review.html`) · Median, mean and 90th percentile (`internal-docs/artifacts/forecast/baseline.csv`)

Goal C is broadly similar routes with natural turn and speed variation. Begin with deterministic trajectory prediction. No imitation model trained yet.

Run `python -m skier.forecast`. Two measured Slopes fixes provide speed, bearing and elapsed time. Ten future observations give horizontal endpoint errors on the same complete quality v1 moving windows for all models, within 0.1 s of each nominal horizon. Exclude saved estimates because gap filling can see future context. Quality filtering and the need for uninterrupted future motion select the cohort offline. The processed GPS itself can be noisy. No test days or phone data used.

6,431 training windows across 125 runs on 14 days. 2,272 validation windows across 36 runs on three days. Overlap limits independent evidence. Both splits favor extending a curve at 1–2 s and straight travel at 3–10 s by median error. The better short-term variant differs between splits. On validation, constant curvature wins at 2 s with 3.58 m versus 3.99 m straight. At 4 s straight wins with 11.27 m versus 13.71 m for the arc and 14.86 m with acceleration. A turn reversal or noisy curvature can make a sustained arc miss badly. This does not establish which mechanism dominates.

Proposed first target is relative displacement at 1–4 s. Check all horizons, including the 2 s and 4 s benchmarks. Recompute baselines on matched starts if history length, terrain availability or window selection changes. Assess closed-loop behaviour separately.

## First supervised example

Reveal the label (`internal-docs/artifacts/forecast/example.html`). Cypress training day 2024-01-09, run 7, assessed sequence 152. Selected a visible left bend for illustration. Speed 10.931911 m/s is the single input. Use the measured heading of 262.3° only to rotate WGS84 displacements into forward and left axes at the decision point. Measured offsets after one and two seconds are (11.0633, 1.6466) and (22.0649, 5.5461) metres. Only the second pair is the target. Straight extrapolation predicts (21.8638, 0), missing by 5.5497 m. This illustrates one label, not average performance. No training yet.

## Speed only · MSE versus MAE

Learning curves (`internal-docs/artifacts/forecast/speed/review.html`) · History (`internal-docs/artifacts/forecast/speed/history.csv`) · Validation predictions (`internal-docs/artifacts/forecast/speed/validation.csv`)

Run `python -m skier.speed_only`. Both models saw 6,431 measured training windows and were evaluated on 2,272 validation windows. Same measured starts as above. Input is unscaled current speed. Output is forward and left displacement after two seconds. Fixed nominal 2 s straight prediction uses twice speed. Target timestamps range from 1.997 to 2.003 s. No test data, reconstruction or terrain features.

RTX 4050, seed 2028, identical 1→8→2 ReLU networks (34 parameters), Adam at 0.01, batches of 256 in identical shuffled order, 100 passes each. Training averages either squared or absolute errors across both coordinates. Evaluation measures straight-line distance to the measured endpoint. The 90th percentile means 90% of misses are at or below this size.

| Validation | Median m | Mean m | 90th percentile m |
|---|---:|---:|---:|
| Straight | 3.994 | 4.931 | 10.134 |
| MSE | 3.894 | 4.773 | 9.942 |
| MAE | 3.937 | 4.785 | 9.887 |

Validation median started at 31.72 m. By epoch 10 both were below 3.90 m. Epoch 99 favored MAE by 0.006 m, epoch 100 favored MSE by 0.042 m. One seed and overlapping windows across three validation days give little evidence for preferring either loss in general.

The training bend above started at (−3.93, 2.43) m for both networks. MSE ended at (22.19, −0.50), MAE at (21.94, −0.64). Measured (22.06, 5.55). A nearly straight validation example on 2025-04-19 run 7 sequence 87 at 10.926 m/s measured (22.17, 0.16). MSE predicted (22.18, −0.50), MAE (21.93, −0.64). The models predicted almost the same displacement for the two examples despite the different turns. Next experiment should vary history while keeping the loss fixed and re-evaluating speed alone on matching windows.

## Temporal modelling · four seconds of velocity history

Comparison (`internal-docs/artifacts/forecast/history/review.html`) · Scores (`internal-docs/artifacts/forecast/history/scores.csv`) · Predictions (`internal-docs/artifacts/forecast/history/validation.csv`) · Failed initialization (`internal-docs/artifacts/forecast/history_zero/scores.csv`)

Used five measured forward/left pairs (−4 through 0 seconds) in current heading coordinates. Positive lateral velocity points left. Oldest first. Current lateral velocity is zero. Required all five observations and the same ten measured future points within 0.1 s of the nominal times. The network sees only past and present velocities. The label is still the two-second position.

GPU, seed 2028, 5,254 training and 1,904 validation windows. Both networks used eight ReLU neurons, coordinate MSE, Adam at 0.01, identical shuffled batches of 256 and 100 epochs. Standard PyTorch initialization. Width increased from 1 to 10 inputs, so parameters increased from 34 to 106. One seed and overlapping windows limit generalization claims.

| Validation | Median m | Mean m | 90th percentile m |
|---|---:|---:|---:|
| Straight | 3.929 | 4.909 | 10.181 |
| Speed only | 3.755 | 4.727 | 9.783 |
| Constant curvature | 3.517 | 4.724 | 10.352 |
| Velocity history | 3.099 | 3.967 | 8.230 |

The initial attempt copied the speed network and set extra input weights to zero so the two started with identical predictions. After training, six hidden neurons stayed off across validation and the other two activated on only three rows combined. Median error 11.20 m. Switching the history model to default random initialization fixed this run. Multiple initial weights changed, so the cause cannot be narrowed to one set of weights.

March 14 validation examples closest to 12 m/s with at least 4 m of lateral displacement per direction. Run 5 sequence 112 and run 4 sequence 861 had lateral velocities of −2.16 and +2.99 m/s one second ago. Speed only predicted 0.20 m right for both. History predicted 2.83 m left and 9.56 m right. Measured 5.45 m left and 7.19 m right. Directions were correct but magnitudes imperfect. The result supports using recent velocity, without establishing whether all four seconds are necessary.

## Four future positions · loss weighting

Explore the paths (`internal-docs/artifacts/forecast/trajectory/review.html`) · Scores (`internal-docs/artifacts/forecast/trajectory/scores.csv`) · Predictions (`internal-docs/artifacts/forecast/trajectory/paths.csv`)

Ran `python -m skier.trajectory` on the RTX 4050. Same 5,254 training and 1,904 validation starts as the history experiment. Each input is five measured velocity pairs. Four future positions are offsets from the current location using its heading. The 160-parameter 10→8→8 ReLU network predicts all four simultaneously. Both fits use identical initial weights, seed 2028, Adam at 0.01, 100 epochs and matching batches of 256. A repeat with the same seed reproduced the score file.

The loss averages squared errors over both axes at each time. Equal weights give each time 25%. The early experiment uses 40%, 30%, 20%, 10%. This changes the penalty for a given miss. Large distant errors can still dominate because errors are squared. Evaluation uses unweighted distance in metres at each time.

| Validation median | 1 s | 2 s | 3 s | 4 s |
|---|---:|---:|---:|---:|
| Best mathematical forecast per horizon | 1.07 | 3.52 | 7.46 | 11.52 |
| Equal | 1.13 | 3.16 | 6.47 | 9.99 |
| Early | 1.08 | 3.06 | 6.25 | 9.66 |

Early had lower mean and median errors across horizons, but higher 90th percentiles at all four (24.27 vs 23.98 m at 4 s). This is one initialization on overlapping windows, so treat early as a demo candidate. On the March 14 run 5 example, early anticipated only 4.29 m left versus 22.11 m measured after 4 s. Run 4 predicted 20.27 m right versus 22.52 m measured but overshot forward by 10.04 m. No simulator feedback in this experiment.

## Closed loop · introductory project demo

Video (`internal-docs/artifacts/forecast/loop/skier.mp4`) · Simulation and forecasts (`internal-docs/artifacts/forecast/loop/runs.json`)

Reused Whistler validation examples from March 14 2026, run 5 sequence 112 and run 4 sequence 861. Used early.pt, a 12° open synthetic slope aligned with launch heading, the 70 kg coupled skier, 500 Hz physics and 20 Hz video frames. Each trial uses 50 controller actions over ten seconds plus a final forecast for display. At 5 Hz steer toward the two-second forecast using pure pursuit and brake relative to its implied average speed. No subsequent GPS enters the skier. The seed history is resampled between its five measured velocities. At t=4 s the entire window comes from simulation. The separate recorded reference refreshes forecasts once per second.

Both forecast paths agree at launch. Both trials stay moving. Run 4 initially turns right as recorded, but much less. Run 5 initially turns left, then steers right. At t=2 s the model fed recorded velocities aims 12.83 m left over the next two seconds in the launch frame. With simulated velocities the identical model aims 1.83 m right. At t=4 s the simulation has moved 0.75 m right of the launch axis, GPS 22.11 m left. Closed-loop inputs depend on earlier actions. The difference includes controller response and terrain mismatch. These demos do not isolate model error or demonstrate obstacle avoidance.

## Follow-up experiments A, B and C

Interactive comparison (`internal-docs/artifacts/forecast/improve/review.html`) · A (`internal-docs/artifacts/forecast/loop/diagnostic.json`) · B (`internal-docs/artifacts/forecast/improve/capacity.csv`) · C (`internal-docs/artifacts/forecast/improve/terrain.csv`)

A is diagnostic only. The same controller aims at the recorded position two seconds ahead relative to the simulated skier. Interpolate between nominal 1 Hz observations, replan at 5 Hz and stop after 8 s so all targets stay within the recorded ten seconds. Average the eight one-second position misses per run. Providing the future reduces tracking error from 17.36 to 2.13 m on Run 4 and 34.73 to 2.85 m on Run 5. This privileged target corrects accumulated drift. These two paths are feasible to follow approximately. No future GPS enters learned inputs or autonomous control.

B holds the early-weighted training recipe, seed 2028 and 5,254 / 1,904 splits fixed. Report mean Euclidean miss over all four horizons and average simulated distance from GPS at seconds 1–10 over two starts.

| Hidden units | Training m | Validation m | Simulation m |
|---|---:|---:|---:|
| 8 | 5.52 | 6.24 | 33.29 |
| 32 | 5.27 | 5.95 | 31.92 |
| 64 × 64 | 5.33 | 5.88 | 30.53 |
| 128 × 128 | 5.16 | 5.78 | 32.26 |

The largest network forecast best. Simulation rankings varied by start. One seed and two simulations are insufficient for choosing a replacement. No clear evidence here that increased capacity alone fixes feedback drift.

C uses only the original training split's seven Cypress days because all original validation windows are at Whistler, outside the detailed map. Four 2024 days train (570 windows), three 2025 days validate (215). Use a 17 m box-smoothed bare-earth map at the current position. Project slope-parallel gravity horizontally and rotate into forward/left coordinates, correcting grid heading. Use a single 32-unit hidden layer, paired seeds 2028–2030, zero initial weights for the two new inputs and identical shared parameters. Both models start with identical predictions. Adding gravity reduced the two-second median in each seed (average 2.553 to 2.447 m), but increased the overall mean each time (4.947 to 4.991 m). This local signal alone has mixed support. No inference about terrain ahead or closed-loop benefit. Keep the original demo.
