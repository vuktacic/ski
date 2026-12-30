# MuJoCo stage 1 · plane experiment

Run `.venv/bin/python -m skier.plane` with mujoco 4.2.0. Run `.venv/bin/python -m unittest tests.test_skier_plane` for analytic and motion checks. Grip example (`internal-docs/artifacts/physics/grip.html`).

One rigid body with two translation joints in the slope plane. Gravity is rotated into that frame, with x downhill and y left when facing downhill. MuJoCo integrates gravity and controller forces with a 2 ms Euler step. No second contact friction. This is a fixed plane and cannot yet follow a changing terrain normal.

The policy asks for signed curvature in the slope plane (left positive, in inverse metres) and braking from 0 to 1. GPS curvature is horizontally projected, so convert the reference path to the slope surface before fitting. With left unit normal n and in-plane gravity g, the lateral request is m(v²κ − g·n). No automatic speed regulation. At rest use the fall line as the initial direction.

Experiment defaults only. Mass 80 kg, slope 20°, grip coefficient 1.5, glide coefficient 0.04, air density 1.1 kg/m³, effective drag area 0.5 m². Normal load N = mg cos θ. Glide resistance 0.04 N (coefficient times normal load) and drag ½ρCdA v² oppose travel. Cap dissipation at the impulse needed to stop in a step. Braking gets first claim on a circular edge-force budget of 1.5 times normal load. Lateral force gets the remainder in quadrature. Passive glide is separate. This is a design choice, not measured ski behaviour. No independent ski orientation, snow deformation or skid model.

Tests cover bare gravity, straight traverse and loss of grip, force allocation, resistance, stops, and linked flat turns. Euler integration adds small speed drift in turns. Before using real slopes, check timestep sensitivity, calibrate the coefficients and compare braking priority against steering priority. No ML.

## Cypress · first inverse dynamics check

Chart (`internal-docs/artifacts/physics/demand.html`) · Intervals (`internal-docs/artifacts/physics/cypress.csv`). Run `.venv/bin/python -m skier.demand` with the [pilot raster](terrain.md). Of 2,883 adjacent measured quality v1 pairs at 0.8–1.2 s, 569 lacked terrain at either end and 20 lacked complete terrain patches. The remaining 2,294 span 59 runs on seven training days. Includes traverses. No reconstructed measurements or model fitting.

Treat GPS speed as horizontal. Rotate true bearings to grid axes, fit a plane around the midpoint, lift both velocity vectors onto it, project their change per second onto the left direction at the heading bisector and subtract lateral gravity. Divide by static g cos slope. Limitations include bare ground, snow, speed convention, straight line velocity differences on sharp arcs, no dynamic normal load or braking estimate, and smoothing from GPS cadence.

The stricter exploratory screen requires both endpoint altitude differences from terrain within 5 m of their run median and displacement velocity within 3 m/s of average recorded velocity. These cutoffs do not establish alignment. March 17 2024 has particularly large residuals. Retained 1,595 intervals across 56 runs on seven days. At 10 m patch radius, absolute lateral demand / normal load has median 0.171, p90 0.472, p95 0.550 and p99 0.714. Median absolute acceleration after compensation is 1.64 m/s² and p95 is 5.12. Full covered p95 ratio is 0.544. Stricter p95 ratios for 5, 10 and 20 m radii are 0.503, 0.550 and 0.647. Terrain scale matters. Adjacent pairs share observations.

Keep the simulator grip limit of 1.5 provisional. No covered 10 m interval exceeds it in lateral demand alone. Do not equate a demand percentile to capacity. Check joint braking and steering demand, including sensitivity to assumed glide and drag, before adjusting the controller.

## Longitudinal resistance and combined demand

The interactive chart (`internal-docs/artifacts/physics/demand.html`) now defaults to combined demand at a candidate limit of 1.0. Simulator defaults are unchanged. On each local plane, estimate net resistance per kg as mean gravity along the two endpoint directions minus change in surface speed per second. Subtract assumed glide and mean endpoint quadratic drag. Save the signed residual and use its positive part as a braking proxy in the simulator's friction circle. No direct evidence of deliberate braking. Snow losses, posture, wind, speed measurement and terrain errors can enter this residual.

For the 1,595 stricter intervals at 10 m, median total resistance is 1.470 m/s². Separate medians for glide, drag and residual are 0.384, 0.494 and 0.548 m/s². Medians need not add. Varying assumed glide coefficient and drag area together from (0.02, 0.30) through (0.04, 0.50) to (0.06, 0.70) gives median residuals 0.947, 0.548 and 0.150 m/s². Negative counts are 35, 176 and 586. The recordings alone do not uniquely separate the three effects.

Combined demand at default resistance has median 0.195, p95 0.584, p99 0.754 and maximum 1.070. Only 1 interval exceeds 1.0 (2 of 2,294 before the stricter screen). At 5/10/20 m terrain radii the strict exceedance counts are 2/1/3. January 11 2025 run 3 seq 37–38 exceeds 1 at all three scales. A 1.0 cap is a useful simulation candidate. The sampled maximum cannot establish physical capacity.

## Quantile regression · Cypress

Interactive fits (`internal-docs/artifacts/physics/quantiles.html`) · Coefficients and day sensitivity (`internal-docs/artifacts/physics/quantiles.json`). Run python -m skier.demand then python -m skier.quantiles in the project environment with SciPy. Same 1,595 screened pairs across 56 runs on seven training days. The response is total resistance per unit mass before passive losses are subtracted. Predictors are g cos θ and ρ times the mean squared surface speed divided by 2m. No intercept. Assumed 80 kg and 1.1 kg/m³. Neither simulator coefficient goes into the fit. For display only multiply both axes by median normal acceleration divided by local normal acceleration.

At a 10 m terrain radius, fitted (glide, drag area in m²) pairs were (0.0223, 0.469) at 5%, (0.0383, 0.490) at 10%, (0.0489, 0.488) at 15%, (0.0608, 0.546) at 25% and (0.0896, 0.570) at 50%. The tenth percentile costs nine times as much per unit of overprediction as underprediction. Predicting each day from the other six put 9.7% of pooled intervals below their line. That checks percentile behavior, not absence of braking.

At 10%, omitting one day at a time gave glide 0.0267–0.0473 and area 0.410–0.604 m². Those are sensitivity ranges, not confidence intervals. The 5 m and 20 m terrain radii gave (0.0330, 0.532) and (0.0293, 0.551). Keep 0.04 and 0.50 provisionally. No percentile is established as passive glide. A controlled straight glide at several speeds with known posture and no braking would be more informative.

## 70 kg update and scripted replay

The skier supplied 70 kg. Previous 80 kg figures above are historical. Recomputed quantiles (`internal-docs/artifacts/physics/quantiles.html`) give glide 0.0383 and drag area 0.4291 m² at the tenth percentile and 10 m radius. Only CdA/m is identified at fixed air density, so scale the provisional area from 0.5 to 0.4375 m² to preserve drag acceleration. This leaves demand ratios unchanged. The demand chart (`internal-docs/artifacts/physics/demand.html`) and interval CSV now use 70 kg. No extra equipment mass assumed.

Run python -m skier.replay for the 26 second comparison (`internal-docs/artifacts/physics/replay.html`). Synthetic unbounded 20° plane, traverse at initial 12 m/s, heading feedback tracking a ±48° wave every 8 s from 2 s, target speed 11 m/s and full braking at 21 s. Same feedback law, different actions as motion and grip change. Trial grip 1.0 versus 0.6. General Plane default remains 1.5 for the earlier force experiment. First sampled speed below 0.01 m/s at 22.68 and 25.04 s. Downhill travel after braking starts is 7.83 and 20.75 m. Halving timestep from 2 to 1 ms moved final positions by under 2 cm. No learned policy or skiable boundary model yet.

## Cypress handoff and heightfield smoke test

Use terrain.surface.Terrain.load() on the merged elevation_1m.tif. EPSG:3157 local grid east and north relative to (485500, 5472000), height in CGVD2013 metres. Use patch() to reject gaps and get south-first samples. Smooth only a verified complete patch with a buffer if needed. The terrain thread reported that global smoothing can spread NaNs. Mesh renders are separate. A ground coverage mask is not a skiable boundary.

Run PYTHONPATH=. .venv/bin/python docs/project/check_hfield.py from repo root. Cypress 2025-01-18 run 6, seq 124–144, measured 20 s, terrain drop 36.01 m. Patch (156, −365, 448, −218) contains 292 × 147 cells all from source 1. Center the MuJoCo heightfield on the first and last cell centers, use half the center span for x and y, normalize heights to [0,1] and translate by minimum height. Vertical MuJoCo rays at 21 measured positions differed from bilinear surface heights by median 0.95 mm, max 9.11 mm. This checks coordinate and interpolation agreement only. No dynamic descent yet. Use the measured corridor first, then consider the longer Jasey Jay Anderson’s segment. Establish skiable edges separately before evaluating departures.

## First Cypress simulation

Replay (`internal-docs/artifacts/physics/mountain.html`) · frames and diagnostics (`internal-docs/artifacts/physics/mountain.json`). Run python -m skier.mountain. Uses the 20 s test patch above, a 70 kg body with a 0.45 m spherical contact proxy, three translational degrees of freedom, MuJoCo frictionless normal contact and explicit grip, resistance and drag. Grip limit 1.0. Controller recomputes its local slope frame each step. Grip assumes static normal load, with no steering or braking when out of contact. Initialization uses the recorded horizontal velocity projected onto the local plane by adding the corresponding vertical component.

The patch and 250° compass goal were selected after seeing the run. Both controllers target 12 m/s along the surface. Open ground mode scores 41 directions within ±50° of the goal every 0.2 s, checking clearance 4–36 m ahead. Avoids canopy above 2 m and unknown cells using a soft penalty. This is a heuristic, not a boundary guarantee. Measured fixes after the start are used for comparison only. No training.

With 8 m Gaussian smoothing on buffered ground, fixed heading overlapped flagged canopy in 119/401 samples. Open ground mode had 0/401 and GPS 0/21. Peak horizontal separations at GPS times were 35.73 and 14.67 m respectively. Final separations were 13.54 and 14.67 m. The guided body dropped 36.36 m, with no missed contact steps and maximum penetration 2.09 mm. The initial stiffer 4 m experiment lost contact for 2.33 s in total. With softer contact and 4, 8, 12 m smoothing the fixed heading lost 0.958, 0.028, 0 s. Smoothing removes terrain detail. Recheck on independent segments before generalizing.

Halving the guided timestep from 2 ms to 1 ms changed the final horizontal position by 0.217 m, with a maximum matched-frame difference of 0.220 m. Both runs maintained contact.

## Multi-run Cypress comparison

Playback (`internal-docs/artifacts/physics/corridors/review.html`) · Summary (`internal-docs/artifacts/physics/corridors/summary.csv`) · [Reproduction](../../skier/README.md). From 71 Cypress runs, 26 had a continuous eligible measured window of 21 fixes. Used the first such window. March 17 2024 run 9 lacked a complete buffered patch. The other 25 on seven training days produced 50 completed 20 s descents. The goals are the initial GPS headings, including at junctions. No future heading, destination or path guidance. The pilot used a hand-selected heading and a different start selection, so these results replace it for comparison.

An assumed 20 m radius around 108 OpenStreetMap downhill lines covers 510 of 525 measured fixes after exclusions. With 10 and 30 m radii it covers 451 and 514. Eleven measured fixes lie in blocked cells. This proxy uses mapped water, buildings, parking, canopy above 2 m and smoothed slope over 40°. It cannot establish safe or official boundaries. Twenty metres is exploratory. OpenStreetMap contributors, ODbL. See terrain attribution.

Compared with canopy alone, corridor guidance increased fully inside descents from 16 to 19 of 25. Median per-run mean horizontal error fell from 19.48 to 17.98 m. Of 10,025 sampled positions per mode, blocked overlaps rose from 691 to 751 and unknown overlaps from 4 to 20. Worst cumulative lost contact was 1.35 s. Treat blocked and unknown separately from being off the corridor. Inside rate partly rewards following the very map used for steering. Do not promote this heuristic on that metric alone.

December 27 run 10 stayed inside under corridor steering yet averaged about 169 m from the measured path. The initial southeast heading led away from the skier's later northbound route. Decide what route information should be given to the policy. Keep unconstrained choice separate from imitating style conditional on a destination. Improve avoidance and inspect obstacle overlaps before interpreting trajectories as skiable.

## Free skiing · receding-horizon obstacle avoidance

Interactive comparison (`internal-docs/artifacts/physics/avoidance/review.html`) · All three controllers (`internal-docs/artifacts/physics/avoidance/summary.csv`) · [Reproduction](../../skier/README.md). Same 25 starts, 20 seconds each. No prescribed route or heading. Every 0.2 seconds the planner evaluates 174 candidate steering and braking combinations. Approximate dynamics include gravity along and across the direction of travel, a shared grip budget, snow resistance and drag. It samples at 0.1 s intervals for three seconds and executes only the first 0.2 seconds in MuJoCo. It uses a soft trail preference and a large penalty for approaching blocked and unknown cells. At junctions it can change course away from the starting direction.

Out of 10,025 positions sampled per controller, canopy-only hit 691 blocked and 4 unknown cells, corridor guidance hit 751 and 20, and lookahead hit 24 and 0. Entirely clear runs numbered 20, 19 and 24 respectively. Median run mean horizontal speed was 12.11, 12.11 and 11.67 m/s. Median vertical drops were 44.17, 44.63 and 43.60 m. No sampled speeds below 2 m/s. The new policy had 9,688 samples inside the estimated corridor.

All 24 remaining flagged samples occurred on January 9 2024 run 5 at 0.10–1.25 s. The start travels at 7.52 m/s toward a canopy cell roughly half a metre ahead. The measured line also intersects flagged cells at 1–5 s and 19 s. Keep this case. Check GPS and map alignment before attributing the overlap to a physical obstacle. These comparisons use training days and the planner is scored on the same proxy it sees. Its improvements also reflect removal of the fixed heading. This establishes a scripted simulation baseline only.

## Stage 2 · coupled skis on Cypress

Replay (`internal-docs/artifacts/physics/skis/review.html`) · 25 paired trials (`internal-docs/artifacts/physics/skis/summary.csv`)

The 70 kg skier has a rigid ski pair with four ground contacts, six base coordinates and a leaning torso hinge. The 65/35 mass split, torque gains, grip of 1 and slip response are provisional. The controller asks for lateral acceleration v²κ with cross-slope gravity compensation, then clips to the grip left after braking. Dividing by the estimated normal acceleration and taking arctan gives a target lean. The torso needs time to get there. Actual lean and slip determine the applied side force while grounded. MuJoCo handles normal contact. Active stabilization supplies balance. A low-speed brake hold prevents velocity noise from steering the pair backwards at a stop.

The same free-ski planner ran from 25 identical measured starts for 20 seconds each at 500 Hz. March 17 run 9 lacked complete terrain for both models. The planner closes the loop every 200 ms, so commands can diverge. No measured future trajectory drives it. No training.

| Measure | Stage 1 | Stage 2 |
|---|---:|---:|
| Clear center paths | 24/25 | 21/25 |
| Clear with speed always at least 2 m/s | 24/25 | 20/25 |
| Flagged center samples of 10,025 | 24 | 55 |
| Median run mean horizontal speed (m/s) | 11.67 | 11.71 |
| Median drop (m) | 43.60 | 42.82 |

Stage 2 had 74 frames with at least one flagged pad location across the same four affected runs. These are map overlaps at 20 Hz. Contact does not establish trail safety or carving technique. Median single-ski support was 0.69 seconds per trial. Peak absolute lean reached 46.8°. Slip near standstill is unreliable. December 23 run 2 had 170 slow frames and ended stopped. January 9 run 5 had 31 flagged centers, the most exposure. Replay both before tuning. Test whether accounting for finite lean response in the planner reduces exposure without increasing stops. The paired comparison alone cannot identify the cause.
