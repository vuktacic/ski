# Ski project · technical inventory for the portfolio

**Updated inventory (29 December 2026).** Incorporates the completed follow-up studies: [Student-t & mirror-equivariant GPS reconstruction](../research/reconstruction/student-t.md), [GPS-assisted skier retraining](../research/assisted-skier.md), and [attribution ablations, v2 continuous BC, and MuJoCo KL-PPO RL](../research/rl-skier.md). Earlier v1 baseline numbers are preserved alongside the new results so the full progression is traceable.

Local audit, 28 December 2026. Snapshot through `7ce8856` on main, 63 commits. This is a planning document. The outlines, components and possible experiments are proposals. Numbers below come from saved runs unless explicitly marked as audit calculations.

**Recommended split** — a focused investigation of GPS reconstruction and a shorter systems project about the autonomous skier. The former has the strongest controlled experiment. The latter has the strongest visual and the most interesting attribution problem. They share recordings and quality checks. Only the offline archive analysis used inferred fixes. A reader should be able to trace that split in one diagram.

|Deliverable|Contents|
|---|---|
|[GPS evidence review](gps.md)|From source assumptions through ablations, sampling failure, locked test, covariance and archive application|
|[Three alternative structures](narratives.md)|Section headings, demo pairings, reference-specific editorial choices and endings|
|[Browser handoff](browser.md)|Ten generated JSON examples, schemas, measured sizes, source visualizations, publication boundaries|
|[Local file catalog](catalog.csv)|3,186 files across generated artifacts, source ZIPs and root HTML, including paths, byte sizes and selected SHA-256 digests|
|[Export and cross-check script](inventory.py)|Rebuild the catalog and compact examples from existing files|

## 1 · Objectives and changes in scope

[Original brief and lab notes](../archive/notebook.md) · [decisions](../project/decisions.md) · [pre-intro roadmap](../roadmap-before-intro.md) · [current checklist](../checklist.md)

|Stage|Question and decision|Status|
|---|---|---|
|Personal ski analytics|Find turns, calculate speed loss, radius, entry and exit velocity, consistency, perhaps classify technique and replay it in 3D.|Implemented geometric candidates, speed metrics, variability and descriptive profiles. Physical turn labels and technique classification remain open.|
|Signal investigation|Could phone acceleration locate edge changes? First establish a GPS proxy and try to beat chance alignment.|Completed exploratory baselines. No production edge detector.|
|Offline reconstruction|Can sparse historical recordings support more continuous analysis? Hide known Slopes observations, improve the baseline, model heavy-tailed uncertainty, and verify on a locked 3-day test.|Completed through v2 (`StudentT_ens5`): test NLL 1.942 → 1.500, 95% coverage 87.5% → 96.3%, top-20% risk share 70.9% → 80.5%.|
|Environment and physics|Can a skier descend surveyed terrain with curvature, braking and realistic constraints?|Cypress terrain and a simplified MuJoCo skier implemented. Detailed physical identification was deliberately curtailed.|
|Introductory ML & RL|Learn supervision, time history, forecasting, behavioral cloning, and reinforcement learning through small, interpretable experiments relevant to robotics.|Completed through v2 continuous BC and KL-regularized PPO directly in 500 Hz MuJoCo (strictly `TRAIN`-date launches, 3-seed verified).|
|Working demonstration|Launch once and ski independently without a scripted route, then reduce or eliminate scripted overrides.|Completed: pure-NN RL skier (zero `screen()`, zero `Planner` guard) beats `terrain_only` (78.7 ± 4.6 vs 76/104 across 3 seeds, up to 88/104) and completes 8/8 viable Black Mountain descents with zero flags. Clean Strachan arrivals and exact individual turn rhythm remain open.|

**Experiment lineage.** Use the saved results for chronology within a study. Many early experiments predate their grouped Git commits. Useful anchors are `9a7c756` sources, `57fb4d8` signals, `6530d62` baselines, `b90478f` direct and residual, `75f85b9` masks, `a81650e` locked grid, `61bd3f7` covariance, `c3e1f24` risk, `96a0178` arcs, `2b30e90` and `62d973f` repeatability, `f46c792` weighting, `30cc56f` control, `d54d7b5` evaluation, `e2f8d3a` descents, `2f639dc` traces and `7ce8856` film. Earlier “next step” notes are dated snapshots. In particular the [phase review](../project/review.md) predates the final skier. No training, simulator rerun or new test evaluation was performed for this audit.

## 2 · Datasets and what each can support

[Source audit](../project/audit.md) · [database contract](../project/dataset.md) · [quality manifest](../artifacts/dataset/v1/manifest.json) · [loader](../../dataset/loader.py)

|Data|Evidence|Use and limits|
|---|---|---|
|Slopes processed|21 sessions on 20 dates, 256 runs, 49,108 fixes. Whistler Blackcomb 152, Cypress 71, Sun Peaks 33. 44 equal timestamps and one empty run.|108.93 h elapsed, 40.17 h in run actions. Median spacing 2 s. Gaps ≥5 s consume 19.17 h, including 10.03 h with both endpoint speeds under 2 m/s. Avoid calling this 40 h of continuous moving labels.|
|Slopes raw|49,424 fixes, 48,709 paired within 5 ms.|Source diagnostic. Neither stream supplies independent ground truth.|
|Android|Six runs, 1,571 GPS observations, 107,280 accelerometer samples near 62.5 Hz over about 28.6 min including stops. 1,553 of 1,565 GPS intervals near 1 s.|A single conservative day in fog with roughly 10–15 m visibility. Used for signal work and transfer checks.|
|Enriched archive|50,679 observations + 12,618 estimates = 63,297 rows. 252 of 262 runs got estimates.|Two local SQLite copies preserve the original enriched version and frozen assessment. Source, split, sequence and observation status matter.|
|Quality v1|52,813 eligible rows. Reject problematic times, invalid direction, speeds outside 5–45 m/s, severe mismatch or jumps, unreliable context and high estimated heading risk. Separate review flags for possible ascents and rapid changes.|Offline filtering can exclude valid aggressive motion. Quality flags may use future information. Never provide them as live state.|
|Cypress|Three aligned ground surveys, canopy and mapped features, render meshes and simulation heightfield.|Static bare ground and obstacles. Actual snow surface, traffic, visibility and transient hazards are unknown.|

### Source defects and the value of reconstruction

[Source discrepancy lab](../artifacts/dataset/source-audit/review.html) · [analysis](../research/source-quality.md) · [coverage CSV](../artifacts/dataset/v1/coverage.csv)

* Across 23,508 aligned one-second steps, displacement velocity disagreed with mean endpoint velocity by over 10 m/s in 146 processed versus four raw cases. Of the 146, 141 were in March 2024. One run showed an 86 m discrepancy. Swapping local sections produced 13 severe joins out of 16, including three new ones. Median altitude disagreement was 16.6 m. Keep sources separate and mask problematic stretches. The validation and test dates missed this severe one-second failure mode.
* After quality filtering, Slopes stretches of at least 12 continuous moving steps increased from 5.06 to 12.64 h with reconstruction. Overlapping 13-fix windows rose from 10,896 to 36,776. If five inputs must be measured and eight future targets may be assisted, just 16,482 qualify, a potential gain of **5,586**, including 3,292 on training days. This was an illustrative count. The subsequent forecasting and policy experiments used measured windows.
* The [early independent review](../artifacts/swarm/review/SUMMARY.md) describes a work-in-progress snapshot. Its concerns about exposing flags and ascent marking are useful review history. The current loader, frozen manifest and consumer code establish the actual data contract. Exploratory agent outputs did not become physical labels.

## 3 · Finding turns before training a skier

[Signal notebook](../archive/notebook.md) · [detector experiments](../research/turn-baseline.md) · [arc definitions](../research/turns.md) · [archive review](../research/archive-turns.md)

**Measurement problem.** The phone was inverted in the right trouser pocket, screen toward the thigh and angled inward. Gravity remains in acceleration. Leg movement, sensor rotation, vibration and turn forces are entangled. GPS course is travel direction. A hand-marked peak on the phone can occur during a turn. A GPS sign reversal is a different event again.

|Attempt|What survived|Why it matters|
|---|---|---|
|Manual reveals, centered smoothing at 0.1, 1 and 4 s, Fourier decomposition|1,250 mean-centered Z samples over 20 s imply 0.05 Hz bin spacing. The strongest displayed component explained just 0.44% of centered raw variance. Longer smoothing suppresses detail. Paired turns on the other five runs showed Z higher on the GPS-left arc 85/87 times, median difference +0.839 m/s².|Relative direction is informative once segmented. Neither a frequency peak nor absolute phone tilt gives edge timing.|
|Peaks in rate of change of smoothed Z|63-sample mean, 32-sample offset, 1 m/s³ threshold, 1 s suppression, one-to-one ±0.75 s matches. In 959 s, 607 predictions, 311 GPS reversals, 258 matches. Precision 42.5%, recall 83%, median timing miss 0.312 s.|200 circular shifts averaged 248.7 matches. High event density creates accidental success. Direction agreed on 221/258 matched events, a conditional statistic.|
|Threshold sweep and persistent crossings|11×11 sweep failed to separate the peak rule convincingly from shifts. Comparing 1 s and 5 s averages with 0.25 s persistence gave 417 candidates and 230 matches, F1 63.2% versus shifted 51.0%.|Same exploratory runs. No independent edge validation.|
|Signed GPS curvature|Negate wrapped compass changes for positive left. Divide by trapezoidal speed distance. Integrate same-sign increments to recover swing. Equivalent horizontal radius equals distance divided by absolute swing in radians.|Keep small arcs for review. Break at zero, gaps or rejected steps. Require reversals at both ends for bounded arcs. Radius near straight travel is unstable. Gravity and grade confound entry-to-exit speed loss.|
|Human review and frozen comparison|Run 2 at 72–92 s had +0.94° net but 213.66° accumulated absolute heading change. Another sequence was +21.09°, −3.13°, +17.92°. The skier regarded a separate shallow sequence as effectively straight.|Net change erases cancellations. Absolute change includes jitter. A few judgments do not define a universal cutoff.|
|Apply to Slopes|8,510 observed → 15,468 assisted candidates. Bounded counts 4,809 → 12,501. Among assisted bounded arcs 7,031 touch estimates, 3,227 span one step and 3,697 are under 5°. These groups overlap.|Coverage and additional reversals are different outcomes. [Reversal checks](gps.md) quantify losses and additions against hidden GPS.|

**Personal consistency.** [Repeatability study](../research/repeatability.md) used measured observations from all 20 historical days. Across 1,584 four-second anchors, median speed differences were 4.05 km/h nearby on the same day, 4.99 nearby across days and 7.12 farther away. Heading intensity differences were 2.50, 2.66 and 4.57°/s. Nearby meant within 15 m and 45° of net direction. Terrain helps predict behavior. Reused matches and a single skier preclude identification claims.

Across 2,191 bounded measured arcs with ≥2 steps and ≥20° swing, median radius was 67.8 m and duration 3 s. At 10° and 30° the radii became 82.6 and 61.2 m. Opposite pairs lasted a median 6 s and left was tighter in 586/1,143. Seasonal radii 98, 67, 65 m mix resorts and conditions. Matching 484 Whistler sections in the last two winters gave +1.69 km/h and +0.39°/s. These are descriptive changes. Skill progression and a dominant leg remain unverified.

## 4 · Terrain and the physics detour

[Terrain choices](../research/terrain.md) · [survey checks](../research/cypress-environment.md) · [physics ledger](../research/physics.md) · [reproduction](../../skier/README.md)

* Cypress offered usable survey overlap. A single NRCan tile covered 53/71 complete runs. Merging Metro Vancouver data brought coverage to all 7,295 eligible fixes on 71 runs. The 5 km square has 1 m cells, EPSG 3157 horizontal coordinates and CGVD2013 heights. Alignment mattered at metre scale. Withholding 5% of ground returns yielded 0.10 m surface RMSE. That checks interpolation of ground returns. It says nothing about GPS or snow accuracy. The scene includes roughly 261,000 tree instances and 16, 8 and 4 m mesh variants. Other resorts lack an equivalent completed environment.
* This branch used assisted research and independent checks. The environment log records 73 worker runs, 32 killed, 25 leaving notes. Discarded imagery, scene and simulation attempts are documented there. Cite verified input sources and credit the tooling. Worker conjectures and raw logs are unsuitable as public evidence.
* Reconstructed force demand depended on terrain smoothing. Across 1,595 intervals, 95th-percentile lateral demand was about .503, .550 and .647 at 5, 10 and 20 m scales. A 70 kg mass replaced the illustrative 80 kg. Drag area and mass enter as a ratio. The 10th-percentile fit gave glide .0383 and area .4291 m², close to provisional .04 and .4375. Braking and unmeasured snow make this a modeling choice. On a plane, changing grip from 1 to .6 increased braking travel from 7.83 to 20.75 m.
* Scripted baselines established how much behavior terrain alone could generate. On 25 matched 20 s starts, corridor guidance improved fully inside counts from 16 to 19 while blocked samples **rose** from 691 to 751 of 10,025. A 174-choice lookahead reduced blocked samples to 24. Optimizing corridor membership rewards following the same map used to score it.
* Moving from a simpler body to coupled skis with four contact pads and a lean hinge reduced clear, continuously moving runs from 24/25 to 20/25. Center flags rose from 24 to 55 samples. More realistic response can challenge an unchanged planner. Pad overlap is a map diagnostic. No physical collision, carving or safety validation follows.

## 5 · Supervised forecasting and its failure in feedback

[Study log](../research/forecast.md) · [baseline scores](../artifacts/forecast/baseline.csv) · [history scores](../artifacts/forecast/history/scores.csv) · [rollouts](../artifacts/forecast/loop/runs.json)

Forecasting can only see the past and present. Offline gap filling sees the far side of a gap. The two tasks require different input contracts. The supervised exercises used overlapping measured Slopes windows, selected for complete future labels. Compare models within rows.

|Experiment|Result and decision|
|---|---|
|Straight versus arc, 6,431 train and 2,272 validation|Two-second median endpoint error 3.99 versus 3.58 m. At four seconds straight 11.27 m beat 13.71 m arc and 14.86 m accelerated arc. Short-term curvature expires.|
|Speed-only loss|Two-second median MSE-trained 3.894 m versus MAE-trained 3.937 m. A scalar cannot tell left from right.|
|Five velocity pairs in current coordinates, 5,254 train and 1,904 validation|On this matched subset, speed-only 3.755 m, arc 3.517 m, history 3.099 m. Time is encoded by fixed input order. The zero-extra-weight initialization failed at 11.20 m with mostly inactive units. Random initialization recovered performance. Multiple weights changed.|
|Four future points|Weights .4/.3/.2/.1 versus equal. Four-second median 9.66 versus 9.99 m, p90 24.27 versus 23.98 m. Early emphasis helped typical cases and hurt the tail.|
|Feed predictions to MuJoCo|Two Whistler launches on a synthetic open slope. In run 5 at t=2 s, recorded velocity history aimed 12.83 m left. The same model using simulated history aimed 1.83 m right. Steering modified subsequent inputs. Terrain mismatch and controller response are confounders.|
|Diagnostics A, B and C|Future-informed steering was a diagnostic only. Larger networks improved mean validation error from 6.24 to 5.78 m, with a different rollout favorite. On a separate Cypress split, 570/215 windows, adding local slope gravity over three seeds reduced two-second median 2.553 → 2.447 m while overall mean rose 4.947 → 4.991 m. Local grade alone did not resolve execution.|

## 6 · What actually skis in the film?

[Autonomy log](../research/free.md) · [policy](../../skier/free.py) · [weighting](../../skier/recent.py) · [controller choices](../../skier/refine.py) · [frozen scores](../artifacts/forecast/free/evaluation/scores.json) · [descent manifest](../artifacts/forecast/free/descent/manifest.json)

1. **Learned proposal.** The four-waypoint network was retired from the final demo. An 11→32→32→12 MLP takes speed, recent heading change, two local gravity components and seven map rays. It outputs 11 angle scores from −60° to +60° in 12° increments and a speed prediction. Supervision combines class cross-entropy with normalized speed MSE. No explicit edge labels, video perception or reinforcement learning.
2. **Selection and control.** Every two seconds terrain logic rescores choices over 3.5 s for clearance and progress, then samples a heading. A 5 Hz tracker steers and brakes. A 2.1 s clearance check can replace both commands. The final setting combines 65% heading targets and 6 m clearance. MuJoCo evolves state. There is no prescribed route, destination input or GPS steering after launch.
3. **Early control.** The first fit used 1,388 measured Cypress windows. On one development launch, uniform logits and fixed 12 m/s with terrain logic gave six swings and zero flags versus four swings and zero flags with learned proposals. [Sensitivity record](../artifacts/forecast/free/sensitivity.json). Linked turns alone cannot establish learned style. This comparison has yet to be repeated across the final descent set.
4. **Season weighting.** Five fitting dates, 1,530 examples, older 732 weighted .25 versus 1. Two 2025 development dates supplied 412 windows. The latest Whistler winter lacked Cypress terrain overlap. Angle loss fell 1.482 → 1.430 and speed MAE .615 → .607 m/s. Completion rose 3/5 → 4/5, clear completions fell 3/5 → 2/5. Combined controller settings then gave 5/5 complete and 4/5 clear on these same development starts.
5. **Frozen short evaluation.** 26 starts across eight runs × four seeds. 83/104 lasted 30 s, 75/104 finished clear, 56/84 clear on starts outside the five used for refinement. Seventeen starts cleared all seeds. Five cleared none. Dates had been used in development and trials shared terrain. Two separate launches stopped within a metre of each other. The cause is unresolved. 3,766/14,608 executed ticks were overrides. This fraction cannot tell us the causal contribution of the network.
6. **Style check.** For openings at 24 surviving starts and 96 simulations, recorded versus simulated medians were 12.24 versus 11.95 m/s, 6.47 versus 4.64°/s, radius 64 versus 95 m and duration 3 versus 5 s. Just 18 recorded and 56 simulated qualifying arcs. Speed was closer than rhythm. Different conclusions from the earlier five-start comparison illustrate sensitivity to which openings survive.
7. **Long evaluation.** No restarts. Start at a measured moving fix, allow up to 360 s, score entry within 125 m of the base center at or below 925 m. Strachan 0/12, Black Mountain 5/12. Another two approached base elevation outside the area. Replays to a stop count once. Exploratory launches and seeds. The chosen film is a selected success.
8. **Selected film.** March 17, 2024, run 10 launch, seed 2037. First arrival 72.15 s. The continued coast brings the track to 1,118 m horizontal travel, 263 m drop, 57.7 km/h peak, seven swings of at least 20°. There were 44 high-level observations and 77 overrides in 438 steering updates. The other 361 ticks still used scripted tracking and terrain-scored choices. No defensible percentage of skiing can be attributed solely to the network.

[Final film](../artifacts/forecast/free/descent/2024-03-17-10-2037/Black-Mountain-60fps.mp4) · [trace generation](../../skier/film_trace.py) · [overlay math](../../terrain/film_gpu.py)

The dense 500 Hz rerun matched all 1,752 saved reference poses and 77 overrides. 5,256 moving frames at 1080p60 cover 87.6 s plus four seconds of credits. The scene and rig came from Blender, with a ModernGL final pass. Earlier partial Cycles frames were excluded. The visible terrain and smoothed physics surface differ. The speed-colored trail records executed motion. The dashed line is a **pre-override controller extrapolation**. The fan shows sampled map rays. Violet curvature uses smoothed heading rate offline. It never steers the skier.

## 7 · Closing the attribution gap: v2 BC and MuJoCo KL-PPO

[RL & attribution study](../research/rl-skier.md) · [Attribution script](../../skier/ablation.py) · [v2 Policy](../../skier/policy_v2.py) · [MuJoCo PPO](../../skier/rl.py)

1. **The zero-network bombshell.** Running the exact frozen 104 short starts + 24 full descents with zeroed weights (`terrain_only`: uniform logits + 12 m/s, keeping `screen()` + `Planner`) scored **76/104 clear** and **7/12 Black Mountain finishes** — slightly *ahead* of the original filmed 1,530-window checkpoint (75/104, 5/12). Stripping `screen()` and `Planner` dropped v1 pure-NN to **19/104 clear** (23,286 flagged frames) and **0/24** clear full descents.
2. **Adaptive GPS sampling discovery.** Slopes logs fast runs at 1 Hz (median 12.35 m/s) and drops to 0.5 Hz on slower, tighter terrain (median 9.80 m/s). Restoring all 3,718 reconstructed windows was what first pushed v1 above `terrain_only` (86/104 clear, 8/12 BM, +0 regressions).
3. **v2 continuous BC (zero `screen()`).** Replacing the 11-feature 0.5 Hz binned MLP with 35 skier-centric ray features (distance, elevation drop, corridor clearance, on-trail fraction), exact left-right mirror symmetry augmentation, and a 5 Hz continuous Gaussian actor (`[yaw_rate, target_speed]`, 1 s horizon `bc_v2_h1`) tripled pure-NN clear rate (`19 → 56/104`), achieved `104/104` completion, reached `8/12` BM pure-NN (though still clipping edges: `0/12` zero-flag), and cut guarded overrides by **65%** (`3,194 → 1,112`; `bc_v2_1hz` reached `92/104` guarded clear).
4. **KL-regularized PPO directly in 500 Hz MuJoCo.** Initialized from `bc_v2_h1` and trained strictly on `TRAIN`-date Cypress starts (keeping all 104 `VALIDATION`-date starts untouched) with a 5-term physical reward (downhill drop, 7 m clearance margin, on-trail bonus, human `[6.5, 16.5]` m/s band + smoothness, hit/stop penalties), critic warmup, left-right symmetry loss, and analytic KL penalty to `π_BC`:
   - **Pure-NN (zero `screen()`, zero `Planner` guard):** `kl=0.01` across 3 seeds averaged **78.7 ± 4.6 / 104 clear** (**69.3/84** unseen new starts vs 56/84 original hybrid), **104/104 completion on every seed**, and **8.0/12** BM arrivals (`ppo_v2_kl001_s2028`: **8/12 zero-flag through full coast + 6/12 Strachan arrivals**). `kl=0.00` reached up to **88/104 pure-NN clear** (`7/12` zero-flag top-to-base BM, 11.57 m/s) but with **3.3× higher cross-seed variance** (`77.3 ± 15.1`).
   - **Optional 4 m safety guard (selected final version):** `kl=0.01` averaged **90.7/104 clear** while cutting safety overrides by **−77.5%** (`3,194 → 719`, just **4.9%** of ticks). The selected final checkpoint (`ppo_v2_kl001_s2028`, `guarded_4m`) achieves **92/104 clear** (`4.4%` overall overrides), **8/8 viable Black Mountain zero-flag finishes**, and descends the exact filmed launch (`2024-03-17-10-2037`) in **108.8 s** (arriving at **90.6 s**, 264 m drop, 9 linked turns, **0 flags**) with **only 2 safety overrides out of 544 ticks (0.37%)** versus 77 overrides + `screen()` in the original film.

## 8 · Editorial priorities and remaining work

**Use now.** (1) The GPS mask mismatch (`spacing.json`) and heavy-tailed Student-t calibration fix (`student_t.json`) anchor Article A. (2) The zero-network attribution bombshell → adaptive GPS sampling discovery → v2 BC → KL-regularized MuJoCo PPO progression (`attribution_rl.json` + side-by-side `film.json` vs `rl_descent.json`) anchors Article B. (3) The recorded-history versus self-history feedback fork (`feedback.json`) remains the cleanest conceptual bridge for Article C.

**Remaining open limits (be explicit).** (1) Pure-NN RL reaches the base from Strachan on up to 6–8/12 launches (vs 0/12 previously) but still clips narrow upper-mountain trees (`0/12` zero-flag Strachan). (2) Turn rhythm improved from BC's 133 m to 81–101 m (recorded 64 m) and speed to 11.1–11.6 m/s (recorded 12.24 m/s), but exact personal style fidelity remains partial. (3) All 7 Cypress dates were in the upstream GPS reconstructor's training split; physical edge timing and independent RTK ground truth remain open.

**Limits of the audit.** Local code, main history, research notes, manifests, tables, report data and selected traces were inspected. Preserve source attribution, keep private data local and review each export before public release.
