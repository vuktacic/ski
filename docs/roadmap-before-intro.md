# Historical roadmap · superseded by the [introductory project](checklist.md)

[Phase review and verified results](project/review.md)

**Current milestone — [Trajectory prediction](research/forecast.md).** Measured baselines complete. Choose the first imitation target. Four flagged paths and one stop remain open for closed-loop review.

The goal is to ski like the recorded skier on new virtual terrain, including line choice, speed and turning rhythm. A useful milestone leaves a reproducible artifact and evidence that the next stage can use it. Record both here when status changes. Keep concept lessons in the [learning plan](project/learning.md). Keep private files local.

## 1 · Source data and reconstruction research

- [x] Audit recordings and freeze historical day splits. See [inventory and limits](project/audit.md).
- [x] Establish interpolation baselines, compare residual and direct predictions, contextual inputs and masking patterns. [Controlled experiments](research/reconstruction/controlled.md) · [mixed gaps](research/reconstruction/mixed.md).
- [x] Select a deterministic model, verify 48 fits and score the locked model on three held-out days. [Results](research/reconstruction/grid.md).
- [x] Compare independent and full Gaussian outputs, verify 216 fits and assess calibration and failure cases. [Results](research/reconstruction/probability.md).
- [x] Save indexed train and validation estimates. Their presence alone does not complete stage 2.
- [x] Organize the repository, distinguish tracked code from historical local scripts and preserve experiment artifacts. [Repo guide](../README.md).

## 2 · Enriched dataset · requires stage 1

- [x] Implement a versioned SQLite dataset with stable run keys and original fix indices. Keep duplicates and split motion windows at equal timestamps. [Contract](project/dataset.md).
- [x] Apply the frozen model to eligible gaps across all splits. Flag phone estimates as exploratory. Preserve source data, timing, split and uncertainty.
- [x] Deliver one reproducible local dataset with a run manifest, a documented loader and per-gap reasons for abstention. Retain a measured-only view. Reconcile all 256 Slopes runs, six phone runs and source counts exactly. Verify that inserts are ordered inside gaps and reject cross-run joins. Explicitly account for unresolved intervals and repeated timestamps.
- [x] Report before/after usable moving time and continuous windows by split, resort and gap length. Inspect linked paths, speeds and headings on straight sections, bends, stops and long gaps. Check consistency of displacement with velocity.
- [x] Audit raw and processed Slopes GPS and [trace exposure](research/source-quality.md) without changing the dataset.
- [x] Freeze the non-destructive v1 mask and [verify offline coverage](research/archive-turns.md). Review flagged cases before selecting policy inputs.
- [x] Demonstrate the downstream loader can select a reproducible window, distinguish measurements from estimates and avoid future information in policy inputs. Record which windows are usable and why.

## 3 · Turns and performance · initial review complete

- [x] Phone curvature, candidate arcs, speed, radius, consistency and measurement evidence. Skier found examples plausible. [Review](artifacts/turns/review.html) · [definitions](research/turns.md).
- [x] Validation-only measured vs assisted counts. Candidate count is not accuracy.
- [x] Use the dataset loader across the archive. Deliver per-run and per-arc metrics with source flags, a measured/assisted toggle and run selection by day. Show uncovered runs explicitly.
- [x] [Review ambiguous corrections and straight travel](research/archive-turns.md) with the skier and document added and missed GPS reversals. Keep case 1 as three tentative turns and case 2 as steady heading. Defer traverse identification until terrain alignment. Physical validation remains open.

## 4 · Terrain and recorded replay · current

- [x] [Survey Whistler and Cypress](research/terrain.md). Start with Cypress. Tile 147 alone fully covered 53 of 71 runs. The merged surveys cover all 71.
- [x] Build the [Cypress 3D environment](research/cypress-environment.md) from measured terrain: 1 m ground, trees, meshes and a labelled flyover. Terrain only.
- [ ] Select a fully covered run with continuous observations. Check map alignment, local elevation changes, missing cells and altitude references. Inspect where the track falls relative to the trail. Bare ground differs from the snow surface.
- [ ] Render a short 3D clip with time, speed and a trail. Distinguish measurements, estimates and gaps. Save timed trajectories separately so the same renderer can replay simulations.
- [ ] Validate slope and downhill direction over multiple spatial scales. Document coverage, licensing, coordinate systems and exclusions for the larger Cypress dataset. Assess Whistler and Sun Peaks before claiming cross-resort coverage.

## 5 · MuJoCo physics · two stages only

- [x] **MuJoCo stage 1** ([synthetic plane checks](research/physics.md)) — One rigid body on terrain with bounded turning and braking forces, gravity and drag. Check straight descents, traverses, turns and stops on synthetic slopes before Cypress.
- [x] [Scripted synthetic replay](artifacts/physics/replay.html) with a 70 kg skier, two grip settings, traverse, linked turns and stop.
- [x] [First Cypress heightfield descent](artifacts/physics/mountain.html) with two scripted steering rules and measured GPS comparison.
- [x] Build and test a [candidate trail mask](artifacts/physics/corridors/review.html) on 25 paired segments.
- [x] [Free-skiing lookahead](artifacts/physics/avoidance/review.html) tested on 25 starts. Verified trail edges remain unavailable.

- [x] **MuJoCo stage 2** — [Coupled skis with lean, steering and braking](artifacts/physics/skis/review.html). Tested on 25 matched Cypress starts. 20 stayed clear and moving.

## 6 · Learn line choice

- [x] Free skiing without a prescribed destination or trail. [Initial motion comparison](artifacts/physics/corridors/style.html).
- [x] Compare three [measured motion baselines](research/forecast.md) from 1 to 10 seconds.

- [ ] Choose short future paths or control targets together. Define local terrain and measured history at decision time. Reserve dates and terrain before fitting. Seek fresh recordings for independent confirmation.
- [ ] Compare a simple past-only predictor and a scripted skier with a small supervised imitation model. Compare measured-only and reconstruction-assisted training on identical measured evaluation targets. [Window counts](project/review.md).

## 7 · Autonomous runs and evaluation

- [ ] Feed the skier its own simulated state after initialization. Increase rollout length from a few seconds to full descents. Track drift, stops, corridor exits and unrealistic motion.
- [ ] Compare line choice, speed, turn size and rhythm with recorded skiing and the scripted baseline on held-out runs. Inspect failures alongside successes. Treat turn candidates as approximate metrics.

## 8 · Capstone video

- [ ] Render a recorded reference, a comparable autonomous descent and a run on unseen terrain. Show what the model was given and label replay versus simulation. Save the model, terrain, camera and run settings for reproducibility.

See [decisions](project/decisions.md) for open questions. The [previous checklist](archive/previous-checklist.md) is historical.
