# Autonomous Cypress demonstration

[Follow-up with reconstructed training targets](assisted-skier.md) · The film below uses the original measured-only checkpoint.

30-second video (`internal-docs/artifacts/forecast/free/cypress.mp4`) · Decision log (`internal-docs/artifacts/forecast/free/2025-01-11-7.json`) · Sensitivity (`internal-docs/artifacts/forecast/free/sensitivity.json`)

The earlier trajectory demo was a feedback exercise. It failed to sustain convincing linked turns. This experiment asks whether a hybrid policy can ski independently for 30 seconds on mapped terrain.

## What it learned

1,388 four-fix measured windows from 2024 Cypress runs within the terrain crop. Training on the RTX 4050 used seed 2028, 45 epochs, Adam at 0.003 and batches of 128. An 11→32→32→12 network takes current speed, previous second's heading change, forward and lateral slope gravity and seven rays up to 42 m away. Rays use the static canopy, obstacle and steepness mask. Eleven scores predict a two-second heading change from −60 to +60 degrees in 12 degree bins. The other output predicts speed. Training adds cross entropy on angle classes to MSE on normalized speed. Labels are observed motion changes, not edge switches. The new policy replaces the four-point network for this experiment.

## What the controller supplies

Every two seconds score the model's angle choices for clearance and downhill progress over a 3.5 s projection, then sample one. No forced alternation, prescribed trail or destination. The 5 Hz tracker aims for the resulting heading and speed. The first version crossed flagged cells on four starts. The final version checks a 2.1 s projection every tick. Within 4 m of flagged cells, the scripted avoidance planner can replace both commands. It favors open corridors near any mapped trail. Count only the 150 actions executed before the terminal sample. Physics uses the coupled skier. The same pseudorandom seed is reused across starts. The historical 21-fix window selects an initial condition offline. No later GPS observation is used to steer.

## Results

Each trial ran 30 s. Speeds are horizontal m/s. A turn here is a directional swing of at least 20° between heading extrema. Counts are descriptive. Flags count 20 Hz samples with any pad location in a blocked or unknown cell. The map cannot establish physical collisions.

| 2025 start | Speed range | Swings | Flagged frames | Overrides |
|---|---|---:|---:|---:|
| Jan 1 run 8 | 8.3–12.8 | 2 | 30 | 67 |
| Jan 1 run 9 | 8.2–12.1 | 3 | 0 | 22 |
| Jan 11 run 1 | 9.8–15.9 | 2 | 18 | 20 |
| Jan 11 run 7 | 9.5–13.0 | 4 | 0 | 17 |
| Jan 11 run 8 | 9.5–14.3 | 3 | 13 | 38 |
| Jan 18 run 4 | 5.7–12.3 | 1 | 0 | 28 |
| Jan 18 run 6 | 6.9–12.2 | 2 | 0 | 27 |

Selected January 11 run 7 for the video after reviewing these results. It dropped 48.0 m and linked heading swings +85.7°, −35.6°, +24.7°, −76.4°. Two additional sampling seeds each produced two swings and zero flags on this start. Uniform angle scores and fixed 12 m/s with the same terrain logic produced six swings and zero flags. The autonomy demonstration works, but this control shows that linked turns alone do not demonstrate learned personal style. These are development starts, not a fresh generalization test. Keep the style question open.

## Phase 1 · season-weighted imitation

The paired Cypress experiment uses 1,530 measured examples from five dates, including 732 from winter 2023–24. Give those 732 examples weight 0.25 in one fit and weight 1 in the control. Winter 2024–25 receives weight 1 throughout. Detailed terrain and recordings overlap at Cypress for these two winters. Winter 2025–26 Whistler data does not enter the terrain-conditioned experiment. Hold out January 11 and 18, 2025 from both fits. These dates were used to develop the earlier demo. Score 412 overlapping recorded windows and five simulated starts with one seed.

| Measure | Uniform | Recent weighted |
|---|---:|---:|
| Turn probability loss, lower is better | 1.482 | 1.430 |
| Mean absolute speed error | 0.615 m/s | 0.607 m/s |
| Completed 30 s | 3/5 | 4/5 |
| Completed with zero flagged samples | 3/5 | 2/5 |

On the three starts completed by both policies, compare the first 20 s as 15 four-second sections. Median speed was 12.76 m/s recorded, 11.90 uniform and 11.96 weighted. Median absolute heading movement per second was 2.95°/s recorded, 5.28 uniform and 5.24 weighted. This comparison excludes stalled starts and measures steering intensity, with no claim about physical edge timing. Weighting improved recorded prediction modestly, with mixed rollout results and little change in the measured style gap. Retain both checkpoints. This phase used supervised learning.

## Controller refinement

Recovered descent (`internal-docs/artifacts/forecast/free/refine/recovered/cypress.mp4`) · Run metrics (`internal-docs/artifacts/forecast/free/refine/scores.json`) · Matched motion (`internal-docs/artifacts/forecast/free/refine/style.json`)

On the four completed recent-weighted baseline runs, override ticks accounted for 10–41% of absolute heading movement while active for 4–23% of time. This is an association. The controller engages in difficult terrain and MuJoCo can carry steering response across ticks.

Run `python -m skier.refine` with the recent checkpoint. Use the same five development starts, random seed and 30-second duration. Test 65% heading targets in the terrain projection and tracker, and increase the override trigger clearance from 4 to 6 m. Saved decision angles identify the original network bins.

| Setting | Complete | Complete and clear | Flagged frames in completed runs |
|---|---:|---:|---:|
| Baseline | 4/5 | 2/5 | 8 |
| Smaller targets | 4/5 | 4/5 | 0 |
| Earlier override | 3/5 | 3/5 | 0 |
| Both | 5/5 | 4/5 | 18 |

Both changes recovered January 11 run 8 with three alternating heading swings, 9.57–12.76 m/s, zero flagged samples and 52 overrides in 150 updates. January 11 run 1 still touched flagged cells. Among the three starts completed by every setting, median heading movement across 15 matched four-second windows was 2.95°/s recorded, 5.24 baseline, 5.35 smaller, 4.91 earlier and 4.55 combined. Speed stayed near 12 m/s in simulation, versus 12.76 recorded. The combined setting is the best candidate for completion on this set. These starts informed development and use one seed. Pad flags are map overlaps.

## Phase 1 closeout · frozen evaluation

Video and interactive results (`internal-docs/artifacts/forecast/free/evaluation/review.html`) · Full video (`internal-docs/artifacts/forecast/free/evaluation/cypress-pair.mp4`) · Scores (`internal-docs/artifacts/forecast/free/evaluation/scores.json`) · Manifest (`internal-docs/artifacts/forecast/free/evaluation/manifest.json`)

Run the two commands in skier/README.md under Frozen evaluation. No training or controller tuning. The recent checkpoint and combined controller received just the initial fix plus their simulated state and terrain. We took 13-fix windows with no shared intervals across eight runs on January 11 and 18, 2025. Dates were held out of fitting but used for development. Longer simulated paths can overlap. Seeds 2029–2032 repeat each start. These are correlated trials.

| Starts | Finished 30 s | Finished without flags |
|---|---:|---:|
| Five used in refinement | 19/20 | 19/20 |
| Other 21 | 64/84 | 56/84 |
| All 26 | 83/104 | 75/104 |

17 starts cleared all four seeds. Five cleared none. Of 21 stops, six also had map flags. 14 attempts had any flagged sample, none at launch. The 143 flagged frames mark sampled ski pads overlapping blocked or unknown terrain, with no collision inference. The scripted clearance planner supplied 3,766 of 14,608 executed commands (25.8%). Terrain scoring also affects the network choices. Two starts on separate days (Jan 11 run 7 fix 38 and Jan 18 run 4 fix 136, seed 2029) stopped within a metre of each other. This suggests a repeatable local failure. The precise cause is unresolved.

At 24 starts all seeds lasted through the measured opening. Sample horizontal velocity at those GPS times and apply the same turn criteria to both. The two earliest failures are excluded from style only.

| Measure | Recorded | Simulated |
|---|---:|---:|
| Windows | 24 | 96 |
| Median speed after launch | 12.24 m/s | 11.95 m/s |
| Median absolute heading movement | 6.47°/s | 4.64°/s |
| Bounded arcs | 18 | 56 |
| Left / right | 10 / 8 | 34 / 22 |
| Median effective radius | 64 m | 95 m |
| Median duration | 3 s | 5 s |

The heading comparison changed direction versus the smaller refinement study. This uses more starts, longer windows per measurement and different inclusion rules. Small arc counts, GPS noise and path divergence limit personal style claims. Duration is a rhythm proxy. No edge labels or physical technique claims.

The video pairs Jan 11 run 8 fix 136 with seed 2030 on the left and 2029 on the right. We selected this development start to illustrate different outcomes with identical initial conditions. The last frame on the right freezes at 25.15 s. Both paths stayed clear of flagged cells. The introductory supervised learning and closed-loop demo goal is complete. Reliable mountain navigation and personal imitation remain unproven.

## Continuous autonomous descent · Black Mountain

Film (`internal-docs/artifacts/forecast/free/descent/2024-03-17-10-2037/Black-Mountain-60fps.mp4`) · Launches, seeds and scores (`internal-docs/artifacts/forecast/free/descent/manifest.json`) · Selected trajectory (`internal-docs/artifacts/forecast/free/descent/2024-03-17-10-2037.json`)

The user requested testing the autonomous skier from top to bottom and choosing an interesting run for the detailed Blender scene. No retraining. No GPS playback. No restarts. Each trial starts at the first eligible moving fix from a run. The model and clearance controller never receive the base location or a route. The full site replaces the 1 km patch and the time limit increases to 360 s. Evaluate after simulation. A finish requires entering a 125 m radius around the local main base centre (−340, −430) at or below 925 m.

None of 12 upper Strachan attempts reached the main base. Five of 12 Black Mountain attempts did, all with zero flagged 20 Hz samples. Two others reached about 918 m but stopped outside the chosen area. The starts and seeds are exploratory and share terrain. The five finishes were replayed with identical initial conditions to retain their entire coast to a stop. These replays count once. The chosen trajectory matched exactly through first arrival.

Black Mountain, March 17 2024 run 10 launch, seed 2037. Selected for its large alternating swings, the wooded section and a clear finish. First arrival 72.15 s. Last sample 87.55 s, horizontal distance 1,118 m, drop 263 m, peak horizontal speed 57.7 km/h, seven simulated heading swings above 20°, 77 of 438 steering updates overridden. The original evaluation saved 20 Hz samples. The final film uses the dense rerun below. The day identifies the GPS start only. The scene uses illustrative morning lighting, nearby surveyed trees, a coarser backdrop and an articulated skier. Its ski height follows the displayed mesh. The physics run used smoothed terrain. See skier/README.md for commands.

### Final 60 Hz replay

The 500 Hz rerun recorded 43,800 physics steps. All 1,752 comparison poses and 77 override ticks matched the 20 Hz reference exactly. Linearly sampling at 60 Hz produced 5,256 moving frames over 87.6 seconds. The final shot continues through the last fraction of a second before the stop check. A four-second credit follows the descent.

The camera and skier use the local Blender terrain and rig. The final pass uses ModernGL with custom lighting and shadow maps. The four in-world graphics use the simulated speed, a local radius estimate, all 438 controller projections and all 44 model sensor readings. The trajectory projection is what the terrain check considered before any override. It is a controller extrapolation from the network's chosen heading, not an independent learned future position output. The violet turn geometry uses the direction of travel with a Gaussian-smoothed heading rate (14 frames standard deviation). It is an offline visualization and never feeds the policy.

See skier/README.md for rendering commands and colour meanings. The original partial Cycles frames were excluded.
