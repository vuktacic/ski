# Ski · introductory ML roadmap

**Earlier feedback exercise.** [Closed-loop demo](artifacts/forecast/loop/skier.mp4) · [Experiments and limitations](research/forecast.md).
[Follow-up experiments A–C](artifacts/forecast/improve/review.html) complete. The future-GPS diagnostic remains separate from both training experiments.

## Current goal · autonomous skier

[Selected Cypress demo](artifacts/forecast/free/cypress.mp4) · [All seven results and controls](research/free.md)

- [x] [Retrain using reconstructed future targets and evaluate against the filmed checkpoint](research/assisted-skier.md).
- [x] Ski for 30 seconds autonomously.
- [x] Initiate and link several turns. Four alternating heading swings in the filmed run.
- [x] Maintain reasonable speeds. 9.5–13.0 m/s in that example.
- [x] Respond to nearby terrain. Show controller overrides.
- [x] Use no future GPS for steering, supplied route or manual turn commands.
- [x] Deliver a 30-second 3D video.

This is a demonstration on a selected start. Three of seven runs touched flagged cells. Whether it reproduces personal style remains open.

## 1 · Supervised learning

- [x] Prepare the [measured dataset](project/dataset.md) and [simple forecasts](artifacts/forecast/review.html).
- [x] [Inspect one measured example](artifacts/forecast/example.html). Mark what is known now and hide the future. Reveal where the skier was two seconds later. Express the answer in metres forward and left relative to the current heading.
- [x] Train paired [speed-only networks](artifacts/forecast/speed/review.html) to predict those two numbers from current speed. Use training days for fitting and separate validation days for comparison. Show one prediction before and after training.
- [x] Compare median distance error in metres with straight travel on exactly the same examples. Inspect a straight section and a bend. Keep a poor result if it explains what information the model lacks.

## 2 · Temporal modelling

- [x] Give the same kind of network the last few seconds of motion, in order. Express past velocities in the current heading frame so the model can see turning.
- [x] [Matched history experiment](artifacts/forecast/history/review.html). Keep the target and evaluation examples fixed. Compare with the current-only model and constant curvature. Inspect an example where the same speed occurs in different turns.

## 3 · Trajectory prediction

- [x] Extend the output to four pairs of coordinates, one per second for 1–4 seconds. Plot the predicted path over the recorded one.
- [x] Compare error at each horizon with the [existing forecasts](research/forecast.md) on matching starts. Inspect where the paths diverge.

## 4 · Closed-loop execution and demo

- [x] Use a short open section in the existing simulator. Initialize from recorded motion once. A simple controller steers toward a forecast point and adjusts speed. Predict again using simulated motion. Show where the recording ends and simulation takes over.
- [x] Compare against predictions made with recorded history at every step. Identify a mistake that affects a later prediction, or explain why the two stayed close.
- [x] Save a short video with the skier, predicted path and executed path. Record the model and start settings so we can repeat it.

## Scope

The durations and input choices above are starting points to discuss as we reach each experiment. Use measured Slopes data first. Saved gap estimates can depend on future observations. No further terrain work, physics tuning, turn annotation, full descents or model sweeps are required. The introductory demo tested feedback. The later autonomous demo adds terrain and turn selection. Save ACT, diffusion policies and reinforcement learning for the SO-101.

[Learning plan](project/learning.md) · [Previous roadmap and completed work](roadmap-before-intro.md) · [Decisions](project/decisions.md)

## Recorded skiing consistency

- [x] [Compare repeat passes across days](research/repeatability.md) using measured observations alone. [Interactive results](artifacts/repeatability/review.html).
- [x] [Measure radius, rhythm, side differences and seasonal changes](artifacts/repeatability/style.html). See [definitions and caveats](research/repeatability.md).

- [x] [Phase 1 season weighting](research/free.md) on matched Cypress starts.

- [x] [Test controller refinements](research/free.md). Combined setting completed all five development starts and cleared four.
- [x] [Close Phase 1 with 104 frozen attempts](research/free.md#phase-1-closeout--frozen-evaluation) and [paired video](artifacts/forecast/free/evaluation/review.html). Basic autonomous demo complete. 75 clear finishes, 8 flagged finishes, 21 stops. Style fidelity remains limited. No RL or further tuning.
- [x] [Test continuous top-to-base autonomy](research/free.md#continuous-autonomous-descent--black-mountain) on both sides of Cypress. Five Black Mountain finishes in 24 attempts across both mountains.
- [x] Replay Black Mountain at 500 Hz and verify the saved reference. [Final film notes](research/free.md#final-60-hz-replay).
