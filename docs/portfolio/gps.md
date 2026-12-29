# GPS reconstruction · evidence review

**Follow-up after this snapshot.** Both the GPS reconstructor ([Student-t & mirror-equivariant follow-up](../research/reconstruction/student-t.md)) and the downstream Cypress skier ([v2 BC & MuJoCo KL-PPO](../research/rl-skier.md)) have been upgraded and evaluated on locked/held-out splits. Section 8 below records the new GPS reconstruction results; Sections 1–7 preserve the original baseline chronology.

[Inventory](README.md) · [Demo assets](browser.md) · [Outline A](narratives.md)

**Editorial decision — give this its own article.** There is a complete research question with a tempting wrong answer, a paired experiment that changes the decision, an honest test, and a deployed result. The best hook is a model that gets the *same missing points* dramatically wrong when its neighbors move one second farther away. The second surprise is that the simple method still places the skier better by median error. Both can be shown interactively without training in the browser.

The strongest claim is about recovering **recorded motion between sparse samples**. There is no independent reference for actual missing positions. The archive did gain coverage for offline analysis. Its value for a downstream learned skier remains unmeasured. Keep the turn detector as a consequence and the autonomous film as a cross-link. Avoid a paper-length sweep inside the skier project page.

## 1 · What could be learned from what was saved?

[Baseline record](../research/reconstruction/overview.md) · [window construction](../../reconstruct.py) · [mask implementation](../../masking.py)

* The initial idea was to learn from the six denser phone runs. Their conditions, sample count and recording pipeline differed. All reconstruction fits used Slopes. The phone supplied a small external-source diagnostic.
* Split Slopes **by date before masking**. Fourteen training dates, three validation and three test, with 176, 38 and 42 runs. Overlapping windows would leak near-duplicates through a random row split. Exploratory counts already covered the archive. Validation guided many decisions. The original test dates were consumed once for the locked deterministic evaluation and subsequently processed in the archive.
* Check the undocumented fields. Among 13,803 moving dense training steps the median ratio of displacement speed to mean endpoint speed was 0.994 and median heading disagreement was 2.59°. Course and m/s were plausible. Both signals may originate in the same processing pipeline.
* Of training steps with both endpoints moving at least 5 m/s, 9,418 rounded to two seconds, 97.7% of those rounding to at least two. Stops and long dropouts are a separate problem. Mask interior fixes in contiguous 0.8–1.2 s sequences and score the hidden GPS. Requiring good motion *inside* the window selects easier examples than some real gaps.
* Local coordinates remove absolute position and initial compass orientation. Six base inputs are duration, endpoint displacement forward and left, starting speed, and terminal velocity forward and left. Each outer observation adds its time interval and two velocity components. Add fractional query time for multiple missing slots. That makes 13 inputs for A+, 14 for B+ with elevation change, 15 for C+ with chord descent angle too. This last quantity is computable from existing features. It cannot describe the local fall line across the slope.

## 2 · Baselines worth keeping

Training medians over hidden fixes from the [initial baselines](../research/reconstruction/overview.md). The 4 and 6 s experiments were feasibility work. Deployment supports only selected 2 and 3 s patterns.

|Span|Windows|Straight position|Cubic position|Heading from cubic derivative|Heading from blended velocity|
|---|---:|---:|---:|---:|---:|
|2 s|12,649|0.714 m|0.344 m|3.109°|1.951°|
|4 s|10,799|1.790 m|0.868 m|2.958°|3.895°|
|6 s|9,311|2.915 m|1.456 m|3.466°|5.217°|

Cubic Hermite position uses both endpoint positions and velocities. At short gaps the derivative lost to simple vector blending for heading, so the baseline estimates position and velocity separately. This permits a mismatch between velocity and the derivative of the path. A line drawn between samples is an illustration.

[First fit and geometry experiment](../research/reconstruction/first.md) · [replay](../artifacts/reconstruction/first/replay.html)

At equal endpoint speeds, averaging two arrows gives midpoint speed \(v\cos(\Delta\theta/2)\). The chord cuts inside the circle of equal speed. Interpolating speed and the shortest wrapped heading separately removed much of this artifact. In 528 validation cases with endpoint change ≥30°, median absolute speed error went from 0.803 to 0.361 m/s and signed bias from −0.791 to −0.069. Heading error edged up from 2.73° to 2.80°. The initial network reached 0.319 m/s and 2.19°. An important control for claims about learned physics.

## 3 · Experiment ledger before the final sweep

[Initial experiments](../research/reconstruction/experiment.md) · [controlled comparison](../research/reconstruction/controlled.md) · [context table](../research/reconstruction/context.md) · [first checkpoint results](../artifacts/reconstruction/first/results.json)

The early partial seed-42 [run log](../artifacts/reconstruction/experiment/results.json) is historical. Three fits survive from an earlier plan. Exclude it from selection and count the deliberate rerun once. The first clean cohort had 12,535 context-eligible training examples before 44 implausible speed or vertical-rate exclusions. A processed 113.2 versus raw 17.2 m/s example illustrates why. Final counts were 12,491 train and 4,046 validation.

The fixed objective balances position and velocity using training baseline RMS scales. In metres and m/s respectively,

\[
L=\tfrac12\left(\frac{\|\hat p-p\|^2}{0.578584^2}+\frac{\|\hat v-v\|^2}{1.187704^2}\right).
\]

Raw squared terms would give velocity roughly 81% of baseline loss. Equal normalized weight is a choice. It does not guarantee equal improvement. A residual model predicts a correction added to the baseline. A direct model predicts all four coordinates. ReLU, two 64-wide layers, Adam 0.001, batches of 256 and early stopping after 15 stale epochs anchored the comparisons.

|Completed experiment|Evidence|Decision or limit|
|---|---|---|
|Fresh direct fit, seed 2026|Epoch 52 of 67. Validation loss 1.1536 → 0.6785. Position median 0.301 → 0.333 m while RMS 0.501 → 0.480 m. Heading 2.52 → 1.89°. Speed 0.278 → 0.222 m/s.|Position wins on 46.5% of windows, velocity on 71.6%. Show typical and tail behavior separately.|
|Input changes one at a time|Direct A 0.67854, A with context 0.59770, B with elevation 0.66766, C with elevation and grade 0.66066.|Temporal neighbors made the largest difference. This experiment cannot settle whether terrain matters for choosing a line.|
|Residual target|Cartesian 0.63974, polar 0.65254. Both crossed 0.70 by epoch 8 versus 45 for direct A.|Kept Cartesian residuals even though polar was the stronger stand-alone baseline. Epoch threshold was chosen after inspection.|
|Matched context sweep|11,287 train and 3,752 validation with four neighbors available each side. Direct losses for 0–4 pairs were .69623, .60191, .60673, .62022, .60485. Residual losses .64196, .55946, .54827, .54866, .55991.|One pair captured 88% of the best residual improvement and covered 9,666 of 11,855 eligible real gaps versus 8,254 with two pairs. Same single seed. Different cohort from the previous rows.|

## 4 · The decisive counterexample

[Spacing experiment](../research/reconstruction/context.md) · [mask redesign](../research/reconstruction/mixed.md) · [paired scores](../artifacts/reconstruction/mixed/matched.json)

Both adjacent intervals exceeded 1.5 s in **7,385/9,666** eligible real gaps and **114/12,491** original training examples. The original training task usually removed a single point from dense data. The logger often thinned the whole neighborhood.

Hold 2,410 validation targets, endpoints and query times fixed. Change which surrounding observations the model sees. Lower normalized loss is better.

|Outside spacing|Endpoints alone|Dense training, one pair|Dense training, two pairs|Mixed training, one pair|
|---|---:|---:|---:|---:|
|1 s|.625|.536|.530|.541|
|2 s|.625|.876|.801|.594|

The one-pair advantage reversed under sparse inputs. Mixed training reduced sparse loss about 32% relative to the original one-pair model and cost .005 on dense inputs. The endpoint control stays fixed by construction.

**How to draw it.** On seven consecutive fixes numbered 0–6, show endpoints 2 and 4, target 3, and select neighbors 1 and 5 or 0 and 6. Keep unselected points hidden. Each triple encodes the elapsed intervals P→A, A→B, B→N. For 222 keep 0, 2, 4, 6. Query only 3. Do not draw an invented per-point prediction from these aggregate scores.

Training frequencies gave 15 supported patterns covering 7,949 of 8,016 eligible triples, including 5,912 of type 222. Outer intervals span 1–3 s, central ones 2–3 s with ±0.2 s tolerance. Three-second gaps supply two targets. Draw 8,060 targets per epoch. The mask distribution, sample count and query feature changed together. Attribution to any single change is unresolved.

A separate comparison uses all eligible 222 windows at nominal query times. On 3,071 Slopes validation windows, old / endpoint / mixed losses were .886 / .630 / .603. On 932 phone windows, .955 / .825 / .821. Improvement over endpoints nearly disappears on the phone. These windows overlap. Keep these denominators separate from the matched experiment.

## 5 · Locked deterministic result

[Selection](../artifacts/reconstruction/grid/selection.json) · [48 fits](../artifacts/reconstruction/grid/runs.csv) · [test record](../artifacts/reconstruction/grid/test.json) · [scoring code](../../experiments/grid/train.py)

The proposed 144-fit factorial was cut. Screen three feature sets × depths 1–3 × widths 16, 32, 64, 128 with one seed, then repeat the top three with four more seeds. The screening seed is in each finalist average. A3×64 led initially. Five-seed mean validation loss and SD were B2×128 .6100 ± .0093, C3×64 .6143 ± .0094, A3×64 .6158 ± .0059. The differences are comparable to seed variation. Elevation causality remains open. Lock the median seed of the winner, **B2x128_2027**, 18,948 parameters, epoch 50.

Three held-out days, March 28, April 4 and April 18, 2026. **77,727 overlapping masked queries**, weighted by training pattern frequency times missing slots. Pooled medians are weighted quantiles. Independent day count is three. Lower is better.

|Measure|Cubic + polar|Network|Reading|
|---|---:|---:|---|
|Normalized joint loss|1.1855|.6951|41.4% lower, same direction all three days|
|Position median / p90 / RMS, m|.174 / .547 / .358|.277 / .752 / .462|Position got worse even by RMS here|
|Velocity vector median / RMS, m/s|.824 / 1.674|.606 / 1.030|Direction and magnitude jointly|
|Speed median, m/s|.242|.217|Smaller magnitude gain|
|Heading median|2.700°|1.872°|Useful for analyzing changes of direction|

**New audit cross-check.** Comparing saved per-pattern medians against polar, network wins are 0/15 position, 15/15 velocity, 15/15 heading and 14/15 speed. The first three counts also hold separately on each test date. These strata share data. A reader can verify them in [the compact score file](examples/holdout.json). A cubic-position plus learned-velocity hybrid would need a new evaluation and a path consistency check. No claim of 20 cm physical accuracy follows.

## 6 · Which errors can we anticipate?

[Gaussian design](../research/reconstruction/gaussian.md) · [probability review](../research/reconstruction/probability.md) · [all fits](../artifacts/reconstruction/probability/joint_all.json) · [calibration](../artifacts/reconstruction/probability/reliability.json)

Forward and lateral velocity residuals looked nearly uncorrelated pooled (+.035 to +.059). Sharp left and right subsets had opposing correlations (about −.50 to −.44 and +.37 to +.43). A single diagonal uncertainty estimate can hide directional structure.

Predict four means with four diagonal scales or ten lower-triangular entries. Positive diagonal via softplus plus .001. For residual error \(e\), covariance \(LL^T\), Gaussian negative log likelihood up to a constant is \(\tfrac12\|L^{-1}e\|^2+\sum_i\log L_{ii}\). The log term makes indiscriminately widening uncertainty costly. This describes four coordinates **at one point**. There is no joint path distribution across timestamps.

* Five configurations × two covariance choices × three seeds gave 30 fits. Extend to the remaining 186 to test whether deterministic screening missed a good probabilistic model. Full covariance won 103/108 paired validation NLL comparisons. Best mean 1.8702, A3×128 full. The archive uses **A3x128_full_2028**, selected by median NLL seed. No fresh held-out Gaussian test.
* Across 61,748 weighted validation queries the selected model's nominal 50% and 95% joint regions contained 47.7% and 87.0%. The architecture averages were 51.4% and 88.55%. Keep them separate. Excess tail errors make literal high-confidence promises unsafe.
* Project velocity covariance perpendicular to the predicted velocity and divide the resulting standard deviation by speed. In successive risk fifths mean absolute heading error was 1.04°, 1.60°, 2.11°, 2.92°, 3.84°. The highest fifth contained 67.4% of errors above 10°, versus 30.1% by net heading change and 24.3% by duration. In sharp rightward gaps the heading-change heuristic won 51.8% to 44.5%. Useful for ranking, imperfect for coverage.

## 7 · What survived application?

[Gap counts](../artifacts/dataset/gaps.csv) · [dataset contract](../project/dataset.md) · [quality and turns](../research/archive-turns.md) · [review cases](../artifacts/turns/v1/cases.html)

The Gaussian model filled 12,431 of 25,076 Slopes gaps longer than 1.2 s. Of these, 12,245 had one missing sample and 186 had two. Of the remainder, 497 lacked edge context, 6,945 had unsupported timing, 5,203 failed quality checks. This yielded 12,617 Slopes estimates (8,060 training, 2,206 validation, 2,351 former test) plus one phone estimate. No recursive filling. Estimated altitude stays null. Training estimates are in-sample. The original rows remain identifiable.

Two distinct reversal checks answer different questions.

1. Weighted two-second validation masks, requiring both swings above a threshold. Precision/recall for same-direction recovery were 76.6/63.1% at 0°, 84.3/55.7% at 2°, 87.5/39.6% at 5°. Monotonic interpolation cannot create a hidden heading extremum.
2. Frozen v1, unweighted five-fix validation windows with a returned estimate. Of 3,510, there were 682 preserved, 296 lost, 24 flipped, 186 added and 2,322 unchanged non-events. Among recorded reversals with both sides ≥5°, 328/356 kept direction, versus 354/646 otherwise. The second check conditions on recorded strength and uses quality filtering before masking. Its 328/356 is not the first check's recall.

## 8 · Fixing heavy tails, symmetry, and calibration (locked 3-day test)

[Student-t study](../research/reconstruction/student-t.md) · [Training code](../../experiments/student_t/train.py) · [Phase 2](../../experiments/student_t/phase2.py) · [Locked test record](../artifacts/reconstruction/student_t/test.json)

Three concrete weaknesses from Sections 5–7 had clean, principled fixes:

1. **Left-right mirror symmetry:** Skiing motion in local `(forward, left)` coordinates is reflection-symmetric across the forward axis. Flipping lateral inputs/targets during training and moment-matching `f(x)` with `mirror(f(mirror(x)))` at inference cut validation NLL from `1.885 → 1.772` with zero extra data.
2. **Multivariate Student-t full-covariance NLL:** Replacing the Gaussian quadratic penalty with a 4D Student-t likelihood adds **one learnable scalar** ($\nu > 2$, converging to $\nu \approx 5.4$). Heavy tails automatically downweight GPS spikes during training and replace $\chi^2_4$ with exact $F(4, \nu)$ quantiles — lifting 95% joint validation coverage from `88.4% → 94.3%` and cutting NLL `1.772 → 1.649`.
3. **Regularized Residual MLP + 4 zero-leakage kinematic features + 5-seed Deep Ensemble:** Adding `turn_angle`, `entry_rate`, `exit_rate`, and `accel` (computed solely from `(P, A, B, N)`), elevation `dz` (which now beats `A` by >2× seed SD once noise is tamed), 2-block LayerNorm+SiLU ResMLP with dropout/AdamW, Polar+Cubic residual anchoring, and moment-matching the 5 trained seeds dropped validation NLL to **`1.5173`** (`09_kin_d2w128_ens5`) with **95.2%** joint coverage.

**Why Cubic Hermite midpoint position stayed hard to beat.** At the midpoint $t = T/2$ of a gap $[0, T]$ with fixed endpoint positions and velocities, any symmetric change to the velocity curve integrates to zero midpoint displacement error. Cubic Hermite's midpoint position error is $O(T^4 x^{(4)})$ — already near the ~20–30 cm GPS noise floor — whereas velocity error is $O(T^2)$ (curvature-dominated), where the network beats interpolation by >30%.

Locking `09_kin_d2w128` on validation and evaluating **once** on the untouched 3-day test split (March 28, April 4, April 18, 2026; 77,727 weighted queries):

|Model|Test NLL (↓)|Joint MSE (↓)|Pos Med / RMS (m)|Vel Med / RMS (m/s)|Heading Med|Speed Med|Cov 50% / 95%|Top-20% >10° Risk Share|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Cubic + Polar baseline|—|1.1855|0.174 / 0.358|0.824 / 1.674|2.700°|0.242|—|—|
|Locked det `B2x128_2027`|—|0.6951|0.277 / 0.462|0.606 / 1.030|1.872°|0.217|—|—|
|Deployed `Gaussian_v1` (`A3x128_full_2028`)|1.9415|0.6834|0.282 / 0.460|0.591 / 1.017|1.805°|0.213|0.516 / 0.875|70.9%|
|`StudentT_single` (`09_kin_d2w128`)|1.5658|0.6470|**0.265 / 0.444**|0.567 / 0.998|1.729°|0.210|0.464 / 0.960|77.6%|
|**`StudentT_ens5` (5-seed Ensemble)**|**1.4997**|**0.6307**|0.267 / 0.451|**0.553 / 0.960**|**1.657°**|**0.206**|0.465 / **0.963**|**80.5%**|

Every improvement held on all three test days individually (NLL `−0.442` nats pooled; 95% coverage `95.8–96.5%` on every unseen day vs `85.0–88.5%` for Gaussian v1; top-20% risk quintile capturing **80.5%** of >10° heading errors).

**Downstream value resolved.** Reconstructing 0.5 Hz Slopes gaps also proved decisive for training the downstream Cypress skier: Slopes's adaptive logger samples fast open runs at 1 Hz (median 12.35 m/s) and drops to 0.5 Hz on slower, tighter terrain (median 9.80 m/s). Measured-only policy training threw away technical skiing (`val_full` NLL 1.693 vs 0.565; 39% more safety overrides), whereas training on all 3,718 reconstructed windows lifted hybrid clear runs from `75 → 86/104` and Black Mountain arrivals from `5 → 8/12` with zero regressions.

**Publication boundary.** The evidence now covers synthetic reconstruction, locked 3-day probabilistic calibration (Student-t vs Gaussian), uncertainty ranking, offline coverage, and demonstrated downstream value for Cypress policy training. Physical edge timing, true absolute trajectory against an independent RTK/optical reference, and temporal correlation across multi-step gaps remain open.
