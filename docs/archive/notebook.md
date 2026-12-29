# Ski project notebook · 2026-12-25
[Project checklist and current step](../checklist.md)
[Delivery audit](../project/audit.md) · [Decisions](../project/decisions.md) · [Learning plan](../project/learning.md)

The dated material below is a historical notebook. Use the master checklist for current status and the repository README for active commands.

## Goals and working agreement

Identify individual turns, estimate horizontal radius, entry/exit velocity, speed change and consistency, and investigate technique classification. Replay runs on interactive 3D terrain. Eventually learn a skier policy conditioned on terrain, motion history and heading to imitate personal line choice and rhythm on unseen virtual slopes.

This is hands-on ML education. Codex handles implementation and boilerplate. Discuss formulation, preprocessing, features, model choice, objectives, evaluation and interpretation together before locking decisions in. Understand signals and establish baselines before training. This introduction records the original starting point. See the master roadmap for current status.

Start from calculus and mechanics. AP Calculus 97, exam 5/5, Math 100 differentiation, Physics 170. Comfortable with dot products, familiar with perpendicular direction of cross products and solving systems via RREF. Explain linear algebra geometrically, introduce statistics and ML concepts as needed.

## Recording context

- Across both sources the phone was secured in a pants pocket, top facing down with some forward tilt from the leg. Axes rotate with the thigh. Phone compass direction and GPS direction of travel are distinct. Total acceleration includes gravity and leg motion. Start by inspecting magnitude and individual axes.
- Six Dec 25 runs were conservative in dense fog with roughly 10–15 m visibility. Treat as one condition. Avoid extrapolating cadence or technique to all historical days.
- Slopes audit, 21 sessions across 20 dates, 108.93 h elapsed, 256 runs totaling 40.17 h. Median GPS interval 2 s. Gaps ≥5 s account for 19.17 h within runs, including 10.03 h with both endpoints below 2 m/s. Speed column interpretation provisional. Exploratory filter yields 668 stretches totaling 5.12 h with ≥12 s of 0.8–1.2 s steps and endpoint speeds ≥5 m/s.
- Android, 28.6 min of acceleration spans including stops, 107,280 samples at ~62.5 Hz. Magnetometer and compass, no gyro stream. LocationGps has 1,553 of 1,565 intervals within 0.8–1.2 s. Run 6 includes a 40 s gap. Avoid merging duplicate location providers.

## Initial formulation (historical)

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

## Lab 01 · manual transitions

Open [turn-lab.html](../artifacts/signals/turn-lab.html) locally. Rebuild from the repo root with `python turn_lab.py`. Run 2 at 72–92 s has 21 GPS fixes and 1,250 acceleration samples. The quiet 200–230 s window has median magnitude 9.84 m/s². A transition is provisionally a change in sign of the rate of change of travel bearing. Mark convincing transitions before revealing the overlay. Note uncertain times separately. Export the first pass before editing. Browser storage is local to the viewing context.

The overlay uses analytic derivatives of each cubic for bearing and evaluates at original GPS timestamps. Shift changes which interior fixes survive, keeping the two endpoints. Only hidden positions contribute to the median error. Full GPS and acceleration remain visible as references. With 4 s spacing, zero offset, 15 hidden fixes give median error 1.36 m. Compare missing and extra reversals with manual marks before deciding on smoothing or thresholds. This is an exploratory clip, excluded from future independent testing.

## Lab 01 result · first labels

Skier marked 75, 78, 80, 83, 85, 87, 89 s. Saved in run2-transitions.json. These match all seven local extrema in the observed bearing trace. This checks agreement with a visual reading of GPS, not actual edge changes. Skier noticed relatively stable zeroes and raised noise sensitivity. Run `python -m internal-docs.compare` to compare extrema and north crossings on the displayed 1 s grid. Crossing estimates interpolate the chart's rounded second labels. Four-second offsets 0–3 give 5, 8, 6, 7 extrema and 4, 6, 4, 4 north crossings. The 87 s minimum (+0.5°, reported accuracy 11.3°) is a useful borderline case. Next decide how to treat small reversals before testing a new clip.

## Feature proposal · turn curvature

Skier proposed a hard radius limit or continuous confidence score. Use the arc between successive marked transitions. For smooth motion with positive speed, instantaneous signed curvature goes through zero at a reversal. Run `python -m internal-docs.radius` for signed heading change divided by integrated GPS speed distance, inverted in magnitude for an effective horizontal radius. Assumes one direction of turning within the arc. Values for the six arcs in order are 92.7, 53.9, 45.4, 37.7, 84.3 and 65.4 m. These are exploratory GPS estimates. Curvature measures turn tightness. Confidence also needs evidence about noise and persistence. No cutoff chosen.

## Feature proposals · duration and phone lean

Skier proposed duration of agreeing measurements and side-to-side phone tilt. Run `python -m internal-docs.features` for wrapped GPS increments and mean XYZ total acceleration on each half-open arc using actual timestamps. Two arcs last 3 s and four last 2 s. Same-sign changes are guaranteed here by segmenting at every local extremum. For a future baseline test elapsed persistence in continuous GPS, breaking at gaps. Decide how to handle small opposing increments. Avoid counting interpolated fixes as independent evidence.

Mean Z was higher in all three GPS-left arcs (0.46–0.96 m/s²) than all three GPS-right arcs (0.01–0.29). Exploratory only, selected after inspecting all axes on one clip. Total acceleration mixes gravity, turn forces and thigh motion. No tilt or carve angle inferred. Before inspecting another run, predict higher Z for left than right with comparable phone orientation. Keep GPS-only and sensor-assisted baselines separate.

## Before checking runs 1, 3–6

Right pants pocket, phone top down, screen toward thigh. Skier estimates 15–30° backward tilt so the screen faces partly toward the ground, rotated 30–45° right so it faces inward toward the body midline. Approximate pose, not calibrated angles. Skier suggests FFT to study periodicity.

Fixed exploratory rule for new runs: contiguous GPS steps 0.8–1.2 s with both speeds ≥5 m/s. Use maximal same-sign bearing increments, at least two steps and ≥15° net change. Pair adjacent qualifying opposite arcs sharing a boundary, chronologically without reuse. Compare mean total acceleration Z left minus right per pair. Prediction positive. No tuning on these runs.

Result of `python -m internal-docs.check_z` on runs 1, 3, 4, 5, 6 respectively was 20/21, 15/15, 15/16, 17/17, 18/18 positive. Pooled median paired difference +0.839 m/s². Follow-up order check 43/44 left-first, 42/43 right-first. Relative comparison conditional on two already segmented opposite turns, not standalone accuracy or proof of lean. Same day only. FFT can probe cadence, but tilt and turn forces may share frequencies.

## Fourier lab

Skier knows the conceptual decomposition. Teach via dot products with sine and cosine. Run `python -m internal-docs.spectrum` to regenerate fourier.html. Run 2, 1,250 mean-centered Z samples, 20 s, 0.05 Hz spacing. Direct Fourier coefficients, no taper, 63-sample moving average for display only. Amplitudes 0.552, 0.415, 0.615 m/s² at 0.20, 0.25, 0.30 Hz respectively. Six GPS arcs in 14 s imply about 0.214 Hz assuming two arcs per cycle. Strongest displayed component explains only 0.44% of raw centered variance. Frequency alone cannot identify cause or precise transition times.

## Fourier lab debrief

Skier saw partial matches at 6 and 10 cycles and reports irregular rhythm. Treat cadence as variable. Standard DFT spacing is 1 / window duration, distinct from the sampling rate. Next proposed exercise is to inspect local changes in smoothed Z around irregular GPS transitions, without imposing a constant cadence. Keep the original GPS labels fixed.

## Smoothing lab

Run `python -m internal-docs.smoothing` to build smoothing.html. Time-centered windows use real samples beyond the plot edges, so this is offline smoothing. All subtract the original clip mean. Population standard deviations in m/s² are 1.940 (0.1 s), 0.694 (1 s), 0.162 (4 s). Shared scale for amplitude, individual scales for shape. GPS marks hidden at first. ±0.75 s coverage is an exploratory visual aid only, ignores extra predictions. Same clip has been seen before. Try a fresh clip before claiming generalization. User interested in Intellect4 for routine ML work.

## Fresh pass

Run 3 at 72–92 seconds uses a separate set of browser marks. Rebuild with `python -m internal-docs.smoothing --fresh`. Compare to all sign reversals of wrapped GPS bearing increments, including small corrections. This reference is automatic and noisy. One-to-one matching allows ±0.75 s. The clip was part of the previous aggregate Z check.

Run 3 screenshot labels from acceleration extrema were 75.1, 78.4, 82.1, 85.2, 88.1, 90.1 s. GPS bearing extrema at 79, 80, 84, 87, 89 s. Only 78.4 matches at ±0.75 s. Key example at 75.1 is within a sustained left arc. Test changes between sustained Z levels next. GPS reference includes small corrections.

## Differentiation

Skier identified noise amplification. Run 3, 72–92 s median absolute phone Z slope was 159.75 m/s³ raw adjacent, 4.34 after centered 63-point averaging, 0.565 after the same averaging with a 32-step difference (~0.512 s). Reproduce with python -m internal-docs.slopes_check. Includes real motion and sensor-frame rotation. Smaller slopes do not prove better detection.

## Phase 4 · first detector

[Baseline settings, results and diagnostic](../research/turn-baseline.md). Next inspect failure cases before tuning.

## Virtual skier direction

Skier wants the model to ski like them. Preserve minor adjustments continuously without turning every correction into a new maneuver. Treat a broad arc with minor corrections as one turn. No universal 8° cutoff. Use confidence estimates and separate observed motion from uncertain inferred movement.

Proposed sequence: reconstruct past trajectories using both endpoints, validate on masked observations from each source, then forecast short local paths from past motion and terrain. Evaluate predicted speed, heading, lateral displacement and eventually closed-loop behavior on unseen terrain. A future endpoint is valid for reconstruction only. A trajectory describes visible motion, not unique muscle or ski controls. Training on generated paths as if measured could teach interpolation artifacts. Use same-day acceleration as auxiliary evidence, unavailable in Slopes.

Run `python -m internal-docs.motion`. Hide interior GPS fixes, use endpoint positions and velocities for a cubic, evaluate its derivative at hidden times. Overlapping windows on six runs, 0.8–1.2 s steps, all recorded speeds ≥5 m/s for evaluation. Only the endpoints enter the reconstruction.

| Spacing | Windows | Median heading error | Median speed error | Reconstructed / GPS total absolute bearing change |
|---|---:|---:|---:|---:|
| 2 s | 972 | 4.40° | 0.37 m/s | 118% |
| 4 s | 950 | 4.88° | 0.41 m/s | 87% |
| 6 s | 932 | 6.86° | 0.47 m/s | 63% |

Last column sums absolute wrapped changes at original GPS timestamps, endpoints included, then divides pooled totals. Noise contributes to measured turning. The ratio is neither accuracy nor percent of turns detected. No independent ground truth or trained model.

## Deterministic reconstruction

[Training split, masked data format, benchmarks and proposed target](../research/reconstruction/overview.md). Probabilistic reconstruction follows deterministic.

## Deterministic reconstruction · Dec 26

[Reduced grid and held-out results](../research/reconstruction/grid.md) · [Interactive comparison](../artifacts/reconstruction/grid/report.html) · [Checklist](../checklist.md)
