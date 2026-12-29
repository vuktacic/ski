# MuJoCo plane experiment

From the project root, install `mujoco==4.2.0` in the project environment, then run `python -m skier.plane` and `python -m unittest tests.test_skier_plane`.

The rigid body moves on a fixed incline. Pass signed in-plane curvature (left positive, 1/m) and braking (0–1) to `Skier.step`. MuJoCo applies gravity. The controller adds lateral force, braking, glide resistance and quadratic air drag. Braking takes priority within a shared grip limit. Parameters are illustrative. This model does not simulate individual skis or varying terrain.

## Cypress lateral demand

Run `python -m skier.demand` with NumPy, pyproj, rasterio, the private quality v1 archive and a north-up 1 m EPSG:3157 DTM at `internal-docs/artifacts/terrain/cypress/pilot.tif`. The pilot uses NRCan tile 147 cropped to 484100, 5470300, 486700, 5473400 (west, south, east, north). Contains information licensed under the Open Government Licence – Canada.

The module writes an interactive demand chart and interval CSV under `internal-docs/artifacts/physics/`. It uses measured train pairs only. The signed ratio is the lateral acceleration after gravity compensation divided by static normal acceleration on a fitted plane. The chart shows absolute values. This estimates interval demand, not maximum friction. The stricter view screens run-centered GPS elevation discrepancies and position versus velocity mismatch.

The demand chart also estimates longitudinal resistance in m/s². Adjust glide and drag to see how much residual deceleration remains. Positive residuals serve as a braking proxy when combining forces. Negative values are retained in the CSV. Chart controls do not change the simulator.

## Resistance quantiles

Install SciPy in the project environment. Run `python -m skier.demand` to generate the interval CSV including surface speed squared, then `python -m skier.quantiles`. Open `internal-docs/artifacts/physics/quantiles.html` for the chart. The accompanying JSON contains coefficients from all days together and each leave-one-day-out fit. The regression uses total inferred resistance before subtracting any drag or glide. Drag area is conditional on assumed mass and air density. Low percentiles can include sensor error and braking.

## Scripted replay

Run `python -m skier.replay` and open `internal-docs/artifacts/physics/replay.html`. Both skiers use the same feedback law on a synthetic 20° plane with explicit grip settings of 1.0 and 0.6. The 70 kg mass and provisional drag area of 0.4375 m² preserve the earlier drag area per kilogram. The replay is a controller test, not learned behavior.

## Cypress heightfield replay

Run `python -m skier.mountain` from the project root using MuJoCo, NumPy, SciPy, rasterio and pyproj. Requires the private frozen v1 dataset, plus the terrain build's elevation and canopy rasters. Open `internal-docs/artifacts/physics/mountain.html` to compare both controllers with the recorded track. See [terrain attribution](../terrain/ATTRIBUTION.md).

The pilot uses 20 seconds of Cypress run 6 from January 18, 2025. Only the initial measured position and velocity enter the controller. The test patch and compass goal were chosen with knowledge of the recorded route. The skier is a single rigid body with three translation joints, frictionless MuJoCo normal contact and explicit tangent forces. Its effective grip uses a static normal load approximation. The 8 m Gaussian smoothing scale is an experiment setting, not a measured snow surface. The canopy layer is an obstacle proxy, not a trail map. There is no collision geometry for trees.

## Cypress corridor comparison

Run `python -m skier.corridors` for paired simulations with four CPU workers, then `python -m skier.corridor_report` to generate the private review and CSV under `internal-docs/artifacts/physics/corridors/`. The report can be regenerated from the saved index and trial JSON without running physics again.

Requires the same local sources as the heightfield replay and the terrain survey's cached `~/.cache/ski-terrain/workers/osm/features.geojson`. This EPSG:3157 feature collection uses the properties `class` and `piste:type` and contains downhill lines and building, water and parking polygons. The run index records its SHA-256. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. See [terrain attribution](../terrain/ATTRIBUTION.md) for elevation and canopy.

Take the first eligible 21-fix measured window in each Cypress training run. Simulate 20 seconds starting with the first measured velocity and its compass heading as the goal. Skip incomplete buffered ground. Compare canopy-only steering with steering using candidate open ground within 20 m of mapped downhill lines. This simulated corridor is a heuristic. It excludes mapped obstacles, canopy over 2 m, unknown canopy and smoothed slope over 40°. Score both modes against the same mask at 20 Hz, and compute GPS separations at recorded times within the simulation. The width columns change scoring only. These are exploratory scenarios with no tree collision or verified trail edges.

## Free-skiing obstacle avoidance

After generating the corridor baselines, run `python -m skier.corridors --avoid` then `python -m skier.avoidance_report`. The paired report and CSV are under `internal-docs/artifacts/physics/avoidance/`. The report checks the OSM source hash, matched starts, GPS, shared mask pixels and rollout duration before merging the three paths.

The scripted planner evaluates 29 curvature choices and six braking levels against local slope and clearance. Every 0.2 s it predicts three seconds of approximate motion, holding the candidate for 1.2 s and then commanding zero curvature with speed feedback. MuJoCo executes just the first 0.2 s. The planner prefers downhill progress, clearance, moderate speed and smooth turns. Unblocked ground outside a trail remains available. It has no compass target or supplied route. These are heuristic costs and simplified predictions. Reported overlaps are 20 Hz map samples, not collisions.

## Stage 2 · coupled skis

After the free-skiing avoidance runs, run `python -m skier.corridors --skis` and `python -m skier.ski_report`. Open `internal-docs/artifacts/physics/skis/review.html` or inspect the adjacent summary CSV. Each run uses the same initial GPS state and planner as stage 1. Each planner responds to its own simulated motion.

Two rigidly linked 1.7 m skis have a 40 cm stance and four spherical terrain contacts. A torso hinge responds to the requested lean over time. MuJoCo solves normal contact. Scripted torques stabilize the pair and steer it. The lateral force uses actual lean and slip, with a grip budget shared with braking. The mass split, servo gains and grip are assumptions. This model does not simulate independently moving legs, snow deformation or physical tree collisions.

Stage 2 frames contain time, east, north, height, east and north velocity, slope, brake fraction, yaw, lean, requested lean, slip, contact bits (left 1, right 2), requested curvature, lateral acceleration from ski forces, roll and pitch errors, then four east/north pairs for left front, left rear, right front and right rear. Units are SI with angles in degrees. Positive lean is left. Map exposure counts 20 Hz frames with a flagged center or, separately, at least one flagged pad location regardless of ground contact.

## Measured trajectory baselines

Run `python -m skier.forecast` on the frozen quality database to regenerate `internal-docs/artifacts/forecast/baseline.csv`. Each Slopes forecast uses two measured fixes and scores ten subsequent measured positions at actual elapsed times within 0.1 s of each whole second. Require a complete moving window for every horizon. This selects sustained motion, so the scores do not represent starts, stops or sparse sections. The offline quality mask only selects windows.

Extrapolate straight, along a circular arc, or along that arc with constant tangential acceleration until stopped. Estimate curvature from wrapped heading change divided by trapezoidal distance over the preceding interval. Score horizontal endpoint distance in metres against local east and north displacements derived from WGS84. Samples overlap and longer runs contribute more windows. Reuse identical forecast starts for model comparisons.

## Speed-only training

Run `python -m skier.speed_only` with the frozen quality database. This trains two 34-parameter networks to predict forward and left displacement in metres after two seconds. Both use the same initial weights and batch order. Only the coordinate loss differs (MSE or MAE). Checkpoints, predictions and per-epoch endpoint errors are saved under `internal-docs/artifacts/forecast/speed/`. The script uses CUDA when available. It compares both models with straight travel on identical measured examples.

## Velocity history

Run `python -m skier.history` for the matched two-second comparison or add `--zero-history` to reproduce the alternative initialization. Artifacts go under `internal-docs/artifacts/forecast/history/` and `history_zero/` respectively. Each row uses five measured velocity pairs ordered from four seconds ago through now, rotated into current forward/left axes. Only the current speed reaches the speed-only control. Both models use MSE, identical batches and the same 100-epoch schedule. The 10 s future window retains the baseline cohort rule, though only the 2 s point is a label.

## Four-point trajectory prediction

Run `python -m skier.trajectory` to train two 10→8→8 networks with the same initialization and example order on the velocity-history cohort. Each predicts forward and left displacement at 1, 2, 3 and 4 seconds in the original heading frame. Compare equal weights to normalized weights of 4, 3, 2 and 1 on the per-time coordinate MSE. Open `internal-docs/artifacts/forecast/trajectory/review.html` to inspect every validation path. The adjacent files contain both state dictionaries, scores and validation predictions.

## Closed-loop demo

After training the trajectory model, run `python -m skier.closed_loop` then `python -m skier.loop_video`. The renderer requires Pillow, DejaVu Sans fonts and FFmpeg with libx264. The saved simulation and silent video are in `internal-docs/artifacts/forecast/loop/`.

The early-weighted predictor receives five velocity samples spaced one second apart. The initial four seconds of measured history are interpolated at 5 Hz. Once launched, only MuJoCo contributes new observations. Every 0.2 seconds a pure pursuit controller uses the two-second waypoint to steer and estimates target speed from the distance to that waypoint. Braking compensates approximately for gravity, glide and drag. The open 12° plane is aligned to the initial heading. GPS beyond launch feeds a separate reference overlay at 1 Hz. The skier graphic is schematic. Decorative poles and mountains have no collision geometry.

## Follow-up experiments

After the closed-loop demo, run these modules separately.

- `python -m skier.diagnostic` uses future GPS only to test the controller on the synthetic slope for eight seconds. It writes a separate diagnostic JSON in the loop folder.
- `python -m skier.improve capacity` trains four widths with early weighting on the existing split. It also runs the two ten-second feedback examples with each checkpoint. The model receives only the seed from the saved runs. GPS is used for scoring after simulation.
- `python -m skier.improve terrain` uses the local Cypress elevation raster. It compares a 32-unit network with and without local gravity components. The 2025 Cypress dates serve as a separate validation subset within the original training days. This experiment does not use the Whistler validation scores.

The latter two experiments save CSV metrics, model weights and the capacity rollouts under `internal-docs/artifacts/forecast/improve/`. Mean distance averages the four horizons equally for reporting. Training retains the 4:3:2:1 weighting.

## Autonomous Cypress skier

Run `python -m skier.free` to train the turn classifier and speed predictor and simulate the seven starts. This uses the same terrain, OSM cache and quality database as the corridor experiment. Run `python -m skier.free --check-policy` for two alternate random draws and a uniform-score control. Run `python -m skier.free_video` to render the January 11 Run 7 example. Rendering also needs the generated Cypress trees, ModernGL 5.12 or newer, an EGL context, Pillow, DejaVu Sans and FFmpeg with libx264. The checkpoint, decision logs and video stay in `internal-docs/artifacts/forecast/free/`.

The model sees speed, recent heading change, gravity along and across travel and seven clearance readings. Two-second heading changes are quantized to 11 categories. A sampled choice uses learned scores adjusted for local vertical drop and obstacle clearance. The target speed comes from a second output, bounded to 7–16 m/s. Steering and braking run at 5 Hz. If a short projection approaches flagged cells the scripted planner takes over for that tick. These rules and the terrain mask are approximate. The simulated skier is a hybrid controller.

The recorded window selects an initial position and velocity only. The starting run number identifies the launch, not the path. The video uses simulated pose, illustrative limbs, a smoothed terrain mesh and stylized trees. Map data © OpenStreetMap contributors (ODbL). See [terrain attribution](../terrain/ATTRIBUTION.md).

## Season weighting

Run `python -m skier.recent` for a paired supervised comparison on Cypress. The experiment keeps the turn classifier, controller, seed and training schedule fixed. It compares uniform weighting with quarter weight for winter 2023–24. Scores, checkpoints and rollouts are saved in `internal-docs/artifacts/forecast/free/recent/`. The two January validation dates were used in prior development and are held out of these fits.

## Controller refinement

Run `python -m skier.refine` after `python -m skier.recent`. This reuses the recent-season checkpoint and compares its saved baseline against smaller heading targets, an earlier clearance override, and both changes together. It saves every completed rollout, counts stalls, and compares measured motion over the first 20 seconds of starts completed by every setting. Outputs are in `internal-docs/artifacts/forecast/free/refine/`. To render a rollout there, pass that directory as `--folder` and its JSON stem as `--name` to `python -m skier.free_video`.

## Frozen evaluation

On Linux with the local Cypress layers, frozen GPS database and recent checkpoint, run
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m skier.evaluate` then
`python -m skier.score_eval`. Six workers share the CPU model and terrain.
The manifest in `internal-docs/artifacts/forecast/free/evaluation/` records the
checkpoint hash, settings, four seeds and launch windows. Each window contains
13 consecutive measured fixes. Adjacent windows can share an endpoint. Only
the first fix initializes the skier. The two dates were used during development.

A clear attempt lasts 30 seconds with no ski pad in a blocked or unknown map
cell at 20 Hz. Partial trajectories end at the last saved frame before the
stop check. Motion comparisons use starts where all four attempts cover the
GPS window. Sample velocity at the recorded timestamps, exclude the shared
initial speed, and compare median absolute heading movement per second per
window. A turn requires two or more same-direction steps totalling at least
20 degrees, bounded by reversals. These short windows can miss long turns.

## Full autonomous descent

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m skier.descent 2024-03-17-10-2037`
on Linux with the frozen recent checkpoint and Cypress assets. Each argument
identifies a day, run number and seed. The first eligible measured fix supplies
the launch position and velocity. The controller uses the combined settings
from refinement, with no future fixes, route, resets or destination input.
The physics grid covers the site with a 50 m margin for clearance rays.
Use `--margin 80` to reproduce the initial Strachan trials.

Each attempt continues until a stop, terrain boundary or 360 seconds. Afterward
score the first entry within 125 m of local (−340, −430) at or below 925 m.
This approximate main base area excludes other low exits. The JSON includes
the rest of the trajectory after arrival, plus map flags and override ticks.
Heading swings are the simulator's 20° extrema measure.

To film one of these trajectories in the existing Blender scene, set
`run=internal-docs/artifacts/forecast/free/descent/2024-03-17-10-2037.json`.
Run `python -m terrain.descent "$run"` in the terrain environment, then
`python -m terrain.descent_movie "$run" --title "Black Mountain"`.
The second command needs Pillow, NumPy, Liberation Sans and ffmpeg. The resulting
`descent.mp4` is under the run's stem directory. It shows speed and elevation
in one corner, with progress measured along the simulated line. Add
`--clean` to write `clean.mp4` without graphics during the ride. Both cuts
include five seconds of credits at the end. Existing frames are reused.
Use a fresh output folder if changing an input or camera. The camera follows
the simulated path, with the skier's height and local up vector adjusted to
the visible terrain mesh. Limbs, tracks and lighting are illustrative.
See [terrain notices](../terrain/ATTRIBUTION.md).

### Continuous 1080p60 film

Use the selected Black Mountain JSON from the full descent experiment above.
Run these commands from the repository root using the project and Blender
Python environments respectively.

```sh
ride=internal-docs/artifacts/forecast/free/descent/2024-03-17-10-2037
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m skier.film_trace "$ride.json"
~/.cache/ski-terrain/env/bin/python -m terrain.film_export "$ride"
.venv/bin/python -m terrain.film_gpu "$ride"
```

The first pass checks exact agreement with the original 20 Hz poses and guard
ticks. It records all 500 Hz physics steps and linearly samples motion at
60 Hz. The second pass loads the Cypress Blender scene, extracts local terrain,
conifers and skier meshes, and animates the rig. The final pass uses EGL,
ModernGL, GPU shadow maps and 4× MSAA to rasterize every frame directly at
1920 × 1080 and pipe it to ffmpeg. It writes `Black-Mountain-60fps.mp4`.
The look differs from Cycles. The camera moves continuously. Credits follow
the final pose.

- The solid trail maps horizontal speed to blue, cyan, gold and red at 6, 12,
  14.1 and 16 m/s. The colour scale emphasizes this descent's speed range.
- The violet arc and dashed radius use local horizontal speed divided by
  smoothed heading rate. They fade out in straight sections and at low speed.
- Dashes ahead show the controller's 2.1-second projection every 0.2 seconds.
  Orange indicates that the clearance planner overrode that proposal.
- Seven rays originate at each two-second model observation. A red tip marks
  detected blocked or unknown terrain. The 44 m no-hit reading represents
  an open ray sampled through 42 m.

## Cypress skier with GPS reconstruction

Run from the repository root with the frozen v1 database, Cypress assets and
the original recent checkpoint, evaluation logs and full-descent manifest.
The commands below leave the original checkpoint and movie alone. Two modes
write separate local results under `internal-docs/artifacts/forecast/free/`:

- **Reconstructed future slots only** (`assisted/`, 1,817 windows): requires
  both history fixes to be measured and allows inferred fixes at `t+1` and
  `t+2`.
- **Full reconstructed dataset** (`--full` → `reconstructed/`, 3,718 windows):
  uses all quality-eligible four-fix windows from the frozen v1 database,
  including reconstructed fixes in the two history slots (recovering 0.5 Hz
  alternating `0101`/`1010` sections).

```sh
# Future-slot reconstruction only (1,817 windows)
.venv/bin/python -m skier.assisted
.venv/bin/python -m skier.evaluate --assisted
.venv/bin/python -m skier.score_eval --assisted
.venv/bin/python -m skier.assisted_descents
.venv/bin/python -m skier.compare_assisted

# Full reconstructed dataset (3,718 windows)
.venv/bin/python -m skier.assisted --full
.venv/bin/python -m skier.evaluate --full
.venv/bin/python -m skier.score_eval --full
.venv/bin/python -m skier.assisted_descents --full
.venv/bin/python -m skier.compare_assisted --full
```

The masks in `training.json` use `1` for measured and `0` for inferred.
Validation always requires four measured fixes (412 windows). At runtime the
skier sees only the initial state, simulated history and terrain.

All three arms use the same architecture, optimizer, season weights, 45 epochs
and five seeds (2028–2032). Extra windows add minibatches. Seed 2028 supplies
the rollout checkpoint in each arm regardless of validation rank; the other
seeds measure supervised variance. The comparison checks exact control weight
reproduction on the original training setup, matched starts and seeds,
checkpoint hashes, and shared openings for style. Both policy development days
were available to the upstream GPS reconstructor. Treat these scores as a
development comparison.

## Attribution ablations, v2 continuous BC, and MuJoCo KL-PPO

To isolate how much of the v1 skier came from the neural network versus the
scripted `screen()` heuristic and `Planner` override, run the matched
attribution controls across the 104 short starts and 24 full descents:

```sh
.venv/bin/python -m skier.ablation terrain_only bc3718_no_screen bc3718_pure_nn
```

The v2 pipeline (`skier/policy_v2.py`) replaces the 11-feature, 0.5 Hz binned
policy (and removes `screen()` and `turn_scale=0.65`) with a 35-feature
skier-centric perception vector (kinematics, local slope/clearance, and 7 rays
with obstacle distance, elevation drop, corridor clearance, and on-trail
fraction), exact left-right mirror symmetry augmentation, and a continuous 5 Hz
Gaussian actor outputting `[yaw_rate, target_speed]`.

```sh
# Track 1: Controlled BC ablation sweep (7 configs, 5 seeds each)
.venv/bin/python -m skier.bc_sweep

# Track 2: KL-regularized PPO directly in 500 Hz MuJoCo (TRAIN dates only)
.venv/bin/python -m skier.rl \
  --name ppo_v2_kl001_s2028 \
  --bc internal-docs/artifacts/forecast/free/overnight/bc/bc_v2_h1/actor.pt \
  --kl 0.01 --sym 0.15 --clear-margin 7.0 --clear-coef 0.05 \
  --hit-penalty 12.0 --stop-penalty 6.0 --max-seconds 45.0 \
  --iters 160 --warmup 5 --steps-per-worker 500 --workers 5 --seed 2028
```

RL training spawns episodes strictly from the five Cypress `TRAIN` dates
(keeping the two `VALIDATION` dates and all 104 short evaluation starts
untouched). Final checkpoints are evaluated both **pure-NN** (`use_guard=False`,
zero `screen()` and zero `Planner` overrides) and with an optional 4 m safety
guard. See `internal-docs/research/rl-skier.md` for full multi-seed tables.

### Cinematic film and flyover

This renderer films the v2 policy descents. It runs in the project environment and
does not need Blender. The film above keeps its own renderer. Git tag `film-v1` marks
the code before this one was added.

```sh
python -m skier.policy_trace ppo_v2_kl001_s2028 guarded_4m 2024-03-17-10-2037
ride=internal-docs/artifacts/forecast/free/overnight/rl/ppo_v2_kl001_s2028/film/2024-03-17-10-2037-guarded_4m
python -m terrain.cinema "$ride" descent --still 12 47    # check a few moments first
python -m terrain.cinema "$ride" flyover
python -m terrain.cinema "$ride" descent
```

The trace command re-simulates the descent and stops if its arrival time, duration,
distance, drop or guard count differ from the policy's `report.json`. Use `--draft`
for a half-size preview, `--span 70 74` for a few seconds and `--clean` to leave out
the painted telemetry.

Each frame averages 12 complete images taken at different moments, lens positions and
points on the sun's disc. That produces the motion blur, depth of field and soft
shadows. Haze is marched along every view ray and lit through the shadow maps. Light
comes from the computed sun position at 08:30 on March 17, 2024. Evening sun does not
reach this slope: the mountain blocks it.

| On the snow | Meaning |
| --- | --- |
| Solid trail | Simulated speed, on the same 6 to 16 m/s blue-to-red scale as the first film |
| Green dashes | Where the current steering leads over the next 2.1 s at constant speed |
| Orange dashes | The same, while the clearance guard is steering |
| Fan of thin lines | The seven distance readings the policy receives, refreshed every 2 s |
| Violet arc | Current turn radius |

The path, heading, lean and speed are simulated. Ground, tree positions and tree
heights are surveyed, with the ground eased over about a metre. Limb positions,
clothing, pole plants, snow texture, haze, brightness and camera shake are illustrative.
