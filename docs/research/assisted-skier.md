# Cypress skier · GPS-assisted retraining

[Reproduction](../../skier/README.md#cypress-skier-with-gps-reconstruction) · **Target-only (1,817):** Training (`internal-docs/artifacts/forecast/free/assisted/training.json`) · Short simulations (`internal-docs/artifacts/forecast/free/assisted/evaluation/scores.json`) · Full descents (`internal-docs/artifacts/forecast/free/assisted/descent/manifest.json`) · Comparison (`internal-docs/artifacts/forecast/free/assisted/comparison.json`) · **Full reconstructed (3,718):** Training (`internal-docs/artifacts/forecast/free/reconstructed/training.json`) · Short simulations (`internal-docs/artifacts/forecast/free/reconstructed/evaluation/scores.json`) · Full descents (`internal-docs/artifacts/forecast/free/reconstructed/descent/manifest.json`) · Comparison (`internal-docs/artifacts/forecast/free/reconstructed/comparison.json`)

The original film and original measured-only skier remain unchanged. Two follow-up arms train the same policy architecture on the frozen v1 Gaussian GPS reconstruction:

1. **Target-only (`assisted/`, 1,817 windows, +18.8%):** keeps both input history fixes measured (`11xx`) and admits reconstructed fixes only in future slots (`t+1` continuity, `t+2` target). This excludes 0.5 Hz alternating sections (`0101`/`1010`), dropping 1,901 eligible windows.
2. **Full reconstructed (`reconstructed/`, 3,718 windows, +143.0%):** admits all quality-eligible four-fix windows from the five Cypress training dates within terrain bounds, including reconstructed fixes in the history slots (`0101`: 785, `1010`: 785, `1011`: 143, `0111`: 128, `1001`: 16, `0110`: 16, `0010`: 14, `0100`: 14, plus the 1,817 `11xx` windows).

Validation stays fixed on the 412 fully measured (`1111`) windows across all three arms. The live MuJoCo simulator receives no reconstructed values. All seven Cypress dates were part of the upstream reconstruction training split, so these remain development comparisons.

## Supervised validation (five paired seeds 2028–2032)

All three arms share the `11→32→32→12` network, Adam lr `0.003`, 45 epochs, batch size 128 (12, 15, and 30 updates per epoch respectively), and 0.25 season weight on 2024 dates.

|Arm|Training windows|5-seed mean angle NLL|5-seed mean speed MAE (m/s)|Seed 2028 angle NLL|Seed 2028 speed MAE (m/s)|
|---|---:|---:|---:|---:|---:|
|Measured only|1,530|1.45677|0.64759|1.43013|0.60748|
|Target-only (`assisted`)|1,817|1.44934|0.77078|1.43765|0.68212|
|Full reconstructed (`--full`)|3,718|1.45831|0.77243|1.49020|0.75365|

On offline 412-window validation, adding reconstructed windows leaves 5-seed mean heading cross-entropy nearly flat (slightly lower at 1,817, +0.0015 at 3,718) and increases speed MAE by ~0.12 m/s across all five seeds. Seed 2028 is retained for rollout evaluation in every arm to match the original experiment.

## Matched closed-loop evaluation (seed 2028)

The measured seed-2028 control retrain reproduced every original parameter bit-for-bit (`rtol=0, atol=0`) in both runs. Checkpoint digests, short starts (104 trials), seeds (2029–2032), controller options, full-descent launches (24 trials), and terrain margins were verified automatically. No renderer ran.

|Outcome|Measured (1,530)|Target-only (1,817)|Full reconstructed (3,718)|Full vs Measured (gained / lost)|
|---|---:|---:|---:|---:|
|30 s completion|83 / 104|88 / 104|88 / 104|+5 / −0|
|30 s clear (no sampled pad flags)|75 / 104|85 / 104|86 / 104|+11 / −0|
|30 s clear on new starts (outside refinement)|56 / 84|65 / 84|66 / 84|+10 / −0|
|Clearance override ticks (short runs)|3,766 / 14,608 (25.8%)|3,601 / 14,743 (24.4%)|3,194 / 14,647 (21.8%)|−4.0 pp|
|Black Mountain base arrivals|5 / 12|4 / 12|8 / 12|+3 / −0|
|Strachan base arrivals|0 / 12|0 / 12|0 / 12|0 / 0|

Every single closed-loop gain for the full 3,718-window checkpoint came with **zero regressions** against the measured-only baseline.

On Black Mountain, all three arms stop at the same four upper-mountain flat/dead-end starts (`11-2030`, `5-2033`, `1-2036`, `16-2040`). Among the eight launches that clear the upper flat, the measured-only skier reached the base on 5/8, the target-only skier on 4/8, and the **full 3,718-window skier reached the base on all 8/8** — all with **0 map flags** and 7–12 linked turns each (including `2024-03-17-8-2029`, where measured stopped at 30.6 s, and `2024-03-17-9-2032` and `2024-12-27-4-2035`, where measured missed the base zone). On the filmed launch (`2024-03-17-10-2037`), guard overrides dropped from 77 to 56 and linked turns increased from 7 to 9 (arriving at 89.2 s vs 72.15 s).

## Style on 24 matched openings (96 simulated windows per arm)

|Metric|Recorded|Measured (1,530)|Target-only (1,817)|Full reconstructed (3,718)|
|---|---:|---:|---:|---:|
|Median speed (m/s)|12.24|11.95|11.80|11.33|
|Heading rate (°/s)|6.47|4.64|4.26|4.39|
|Qualifying arcs|18|56|51|43|
|Median turn radius (m)|64.0|95.1|89.2|87.3|
|Median turn duration (s)|3.0|5.0|5.0|4.0|

## Interpretation and caveats

This is a sharp offline-versus-online split: the full 3,718-window checkpoint has *worse* supervised speed MAE (0.754 vs 0.607 m/s on seed 2028) and slightly higher offline angle NLL (1.490 vs 1.430), yet **strictly dominates** the measured-only baseline in closed-loop MuJoCo skiing (+11/−0 clear short runs, −15% override ticks, 8/12 vs 5/12 full Black Mountain descents with zero lost trials, tighter median turn radius 87.3 m and shorter turn duration 4.0 s). Part of that safety gain likely comes from skiing ~0.6 m/s slower (11.33 vs 11.95 m/s) while carving tighter arcs — consistent with reconstructed GPS smoothing slightly lowering target speeds while exposing the policy to 2.4× as many Cypress terrain states.

Rollout comparisons still reflect a single fixed training seed (2028) per arm and development dates seen by the upstream GPS reconstructor. Keep all three checkpoints (`recent/recent.pt`, `assisted/assisted.pt`, `reconstructed/assisted.pt`) and report supervised multi-seed metrics alongside closed-loop rollout results.
