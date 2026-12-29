# Overnight ML & RL Experiment Log (2026-12-28 → 2026-12-29)

Goal: Principled, writeup-worthy improvements to (1) the neural network steering path (BC perception, symmetry, continuous control) and (2) a genuine KL-regularized RL skier trained directly in 500 Hz MuJoCo on Cypress `TRAIN` dates only (`VALIDATION` dates strictly held out).

## Key discovery before Track 1 (22:23 MST)
- **Adaptive GPS sampling bias in Slopes:** Measured-only (`1111`, 1 Hz) Cypress windows have median target speed **12.37 m/s (2024) / 12.33 m/s (2025)**, whereas full reconstructed (`3,718` windows including 0.5 Hz `0101`/`1010` stretches) have median target speed **9.78 m/s (2024) / 9.81 m/s (2025)**. Slopes drops from 1 Hz to 0.5 Hz when the skier skis slower/tighter terrain — so measured-only training threw away the user's slower, more technical skiing, and GPS reconstruction restored it.
- **Why Strachan descents fail in v1:** Inspection of `2025-01-18-4-2030` showed the skier stopped on an open groomed trail (`mask=1`, `clear=5.0m`, `14.0°` slope) because `clearance=6.0` handed control to `Planner`, which slammed `brake=0.75` to avoid a 10 m wide neck.

## Experiment 0 · Attribution Baseline (completed 22:32 MST)
Frozen 104 short validation starts + 24 full-mountain descents on existing v1 stack:

| Variant | 30 s clear | 30 s complete | Guard overrides | Flagged frames | BM arrived (clear) | Strachan arrived |
|---|---:|---:|---:|---:|---:|---:|
| `terrain_only` (zero NN + screen + guard) | 76 / 104 | 80 / 104 | 2,574 / 14,398 (17.9%) | 154 | 7 / 12 (7) | 0 / 12 |
| `measured_1530` (filmed v1 + screen + guard) | 75 / 104 | 83 / 104 | 3,766 / 14,608 (25.8%) | — | 5 / 12 (5) | 0 / 12 |
| `reconstructed_3718` (v1 + screen + guard) | 86 / 104 | 88 / 104 | 3,194 / 14,647 (21.8%) | 88 | 8 / 12 (8) | 0 / 12 |
| `bc3718_no_screen` (v1 NN + guard, no screen) | 81 / 104 | 84 / 104 | 4,089 / 14,573 (28.1%) | 68 | 8 / 12 (8) | 0 / 12 |
| `bc3718_pure_nn` (v1 NN only, no screen, no guard) | **19 / 104** | 94 / 104 | 0 | **23,286** | 3 / 12 (**0**) | 0 / 12 |

Key findings:
1. With zero neural net, `screen() + Planner` already achieves **76/104 clear** and **7/12 Black Mountain finishes** — slightly ahead of the original filmed 1,530-window checkpoint (75/104, 5/12).
2. Stripping away `screen()` and `Planner` drops the v1 11-feature BC network to **19/104 clear** (85/104 hit trees, 23,286 flagged frames), **0/24 clear full descents**, and severe left-turn bias (25/28 turns left).
3. Full reconstructed training (3,718 windows) was what finally pushed the hybrid stack above `terrain_only` (+10 clear short runs, +1 BM finish).

## Experiment 1 · Track 1 BC Ablation Sweep (completed 23:58 MST)
7 continuous Gaussian BC configs (`skier/bc_sweep.py`, zero `screen()` heuristic, 5-seed offline validation + closed-loop MuJoCo evaluation):

| Config | Data | Val-M NLL | Val-F NLL | Yaw MAE | Sp MAE | Pure-NN Clear (Comp) | Pure BM | Guard Clear (Ovr) | Guard BM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_reconstructed` (old 11-dim + screen + 6m guard) | 3,718 | — | — | — | 0.772 | 19/104 (94) | 3 (0 clr) | 86/104 (3,194) | 8/12 |
| `bc_v1_cont` (11-dim cont, no mirror) | 3,718 | 0.5010 | 0.6370 | 5.17°/s | 0.774 | 32/104 (104) | 0/12 | 72/104 (2,424) | 8/12 |
| `bc_v2_nomirror` (35-dim cont, no mirror) | 3,718 | 0.5625 | 0.7077 | 4.85°/s | 0.731 | 36/104 (104) | 0/12 | 88/104 (1,724) | 8/12 |
| `bc_v2_mirror` (35-dim + mirror, h=2, 5Hz) | 3,718×2 | 0.5000 | 0.5645 | 4.90°/s | 0.747 | 40/104 (104) | 6/12 | 88/104 (1,068) | 8/12 |
| `bc_v2_h1` (35-dim + mirror, **h=1**, 5Hz) | 3,718×2 | **-0.0608** | **-0.0807** | 5.38°/s | **0.396** | **56/104 (104)** | **8/12** | 88/104 (1,112) | 8/12 |
| `bc_v2_1hz` (35-dim + mirror, h=2, **1Hz**) | 3,718×2 | 0.5000 | 0.5645 | 4.90°/s | 0.747 | 44/104 (104) | 7/12 | **92/104 (1,060)** | 8/12 |
| `bc_v2_w128` (35-dim + mirror, hidden=128) | 3,718×2 | 0.7622 | 0.9034 | 4.91°/s | 0.761 | 32/104 (100) | 7/12 | 84/104 (1,696) | 8/12 |
| `bc_v2_measured` (35-dim + mirror, measured only) | 1,530×2 | 0.4777 | 1.6925 | 4.87°/s | 0.679 | 56/104 (96) | 8/12 | 88/104 (1,480) | 8/12 |

Key findings:
1. Removing `screen()` and upgrading perception (11→35 skier-centric ray features) + exact mirror symmetry + continuous 1s-horizon control (`bc_v2_h1`) **nearly tripled pure-NN clear rate (19 → 56/104)**, achieved **104/104 completion (0 stops)**, reached **8/12 Black Mountain arrivals pure-NN**, and cut guarded overrides by **65% (3,194 → 1,112)**.
2. At 1 Hz replanning (`bc_v2_1hz`), guarded clear hit **92/104** with only **1,060 overrides** (7.2% of ticks vs 21.8% in v1).
3. `bc_v2_measured` catastrophically overfits the fast 1 Hz subset (`val_f_nll = 1.6925` vs `0.5645`), stops on 8/104 pure-NN runs, and triggers 39% more safety overrides than full-reconstructed training.
4. `hidden=128` clearly overfits on 3,718 windows (`val_m_nll = 0.7622` vs `0.5000`); `hidden=64` is the clean capacity choice.
5. Remaining BC limit: even `bc_v2_h1` still clips tree margins on long pure-NN descents (`0/12` zero-flag BM arrivals, `0/12` Strachan) and turns wider (`133 m` radius) due to unimodal BC mean-averaging — directly motivating **Track 2: KL-regularized PPO in MuJoCo**.

## Experiment 2 · Track 0 GPS Path Reconstruction (Phase 1 completed 23:07 MST)
5-seed controlled ablation on the frozen Slopes train/validation split (3-day test split untouched):

| Model | Val NLL (↓) | ν | Joint MSE (↓) | Pos Med / RMS (m) | Vel Med (m/s) | Heading Med | Speed Med | Cov 50% / 95% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cubic + Polar baseline | — | — | 1.1363 | 0.2941 / 0.5026 | 0.7047 | 2.450° | 0.2295 | — |
| `01_gauss_v1` (`A3x128_full`) | 1.8851 ± 0.0155 | ∞ | 0.6226 | 0.3288 / 0.4872 | 0.5123 | 1.599° | 0.1960 | 0.510 / 0.884 |
| `02_gauss_mirror` (+ mirror) | 1.7718 ± 0.0337 | ∞ | 0.5918 | 0.3221 / 0.4790 | 0.4977 | 1.522° | 0.1978 | 0.536 / 0.900 |
| `03_student_t` (+ Student-t) | 1.6489 ± 0.0301 | 5.58 | 0.5763 | 0.3153 / 0.4695 | 0.4915 | 1.502° | 0.1932 | 0.418 / 0.943 |
| `04_st_resmlp` (+ ResMLP + cos) | 1.6268 ± 0.0210 | 5.37 | 0.5626 | 0.3172 / 0.4680 | 0.4851 | 1.464° | 0.1939 | 0.408 / 0.947 |
| `05_st_polar` (+ polar anchor) | 1.6258 ± 0.0217 | 5.35 | 0.5642 | 0.3147 / 0.4685 | 0.4877 | 1.492° | 0.1937 | 0.408 / 0.948 |
| `06_st_polar_B` (+ elevation `dz`) | **1.5883 ± 0.0165** | **5.37** | **0.5562** | **0.3117 / 0.4637** | **0.4791** | **1.469°** | **0.1887** | 0.391 / **0.942** |

Key findings:
1. Mirror symmetry + Student-t (`nu ≈ 5.4`) + ResMLP + elevation `B` cut validation NLL by **−0.297 nats** (1.885 → 1.588), joint MSE by **−10.7%** (0.623 → 0.556), and lifted 95% joint coverage from **88.4% → 94.2%**.
2. Elevation `dz` (`B`) now clearly beats `A` by >2× seed SD (1.588 vs 1.626) once mirror symmetry & Student-t tame noise.
3. **Why Cubic Hermite midpoint position is hard to beat:** mathematically, at `t = T/2`, any symmetric velocity curve integrates to zero midpoint displacement error (Cubic Hermite error is `O(T^4 · x^(4))`, sitting right at the ~20–30 cm GPS noise floor), whereas velocity error is `O(T^2)` (curvature-dominated, where the network crushes interpolation by >30%). Blending `0.5 * net_pos + 0.5 * cubic_pos` on validation beats Cubic on both median (`0.288` vs `0.294 m`) and RMS (`0.443` vs `0.503 m`), confirming variance on noisy position residuals.

### Track 0 · Phase 2: Regularization, Kinematic Features, and 5-Seed Deep Ensembles (completed 00:01 MST)
Adding dropout (`0.10–0.15`), AdamW (`wd = 1e-3..3e-3`), 4 zero-leakage kinematic features derived solely from `(P, A, B, N)` (`turn_angle`, `entry_rate`, `exit_rate`, `accel`), and moment-matched 5-seed Deep Ensembles:

| Model | Val NLL (↓) | Joint MSE (↓) | Pos Med / RMS (m) | Vel Med (m/s) | Heading Med | Cov 50% / 95% |
|---|---:|---:|---:|---:|---:|---:|
| `07_reg_d2w128` (1-seed / ens5) | 1.5676 / 1.5281 | 0.5556 / 0.5512 | 0.311 / 0.464 | 0.4676 | 1.431° | 0.387 / 0.941 |
| `08_reg_d2w96_do15` (1-seed / ens5) | 1.5755 / 1.5481 | 0.5616 / 0.5582 | 0.313 / 0.467 | 0.4736 | 1.443° | 0.388 / 0.940 |
| **`09_kin_d2w128` (1-seed / ens5)** | **1.5625 / 1.5173** | **0.5573 / 0.5510** | **0.312 / 0.466** | **0.4682** | **1.427°** | **0.409 / 0.952** |
| `10_kin_d2w128_do15` (1-seed / ens5) | 1.5624 / 1.5320 | 0.5553 / 0.5516 | 0.310 / 0.466 | 0.4703 | 1.437° | 0.386 / 0.941 |
| `11_kin_lnmlp` (1-seed / ens5) | 1.5450 / 1.5235 | 0.5641 / 0.5612 | 0.313 / 0.467 | 0.4731 | 1.444° | 0.408 / 0.947 |

Locked validation winner: **`09_kin_d2w128_ens5`** (best NLL `1.5173`, best joint MSE `0.5510`, best heading `1.427°`, spot-on 95% coverage `0.952`).

### Track 0 · Locked Held-Out 3-Day Test Evaluation (completed 00:01 MST)
Evaluated ONCE on the untouched 3-day test split (`2026-03-28`, `2026-04-04`, `2026-04-18`, 77,727 weighted queries):

| Model | Test NLL (↓) | Joint MSE (↓) | Pos Med / RMS (m) | Vel Med / RMS (m/s) | Heading Med | Speed Med | Cov 50% / 95% | Top-20% >10° Risk Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cubic + Polar baseline | — | 1.1855 | 0.1735 / 0.3584 | 0.8244 / 1.6743 | 2.700° | 0.2417 | — | — |
| Locked det `B2x128_2027` | — | 0.6951 | 0.277 / 0.462 | 0.606 / 1.030 | 1.872° | 0.217 | — | — |
| Deployed `Gaussian_v1` (`A3x128_full_2028`) | 1.9415 | 0.6834 | 0.2820 / 0.4603 | 0.5911 / 1.0174 | 1.805° | 0.2130 | 0.516 / 0.875 | 70.9% |
| `StudentT_single` (`09_kin_d2w128`) | 1.5658 | 0.6470 | **0.2653 / 0.4439** | 0.5671 / 0.9976 | 1.729° | 0.2095 | 0.464 / 0.960 | 77.6% |
| **`StudentT_ens5` (5-seed Ensemble)** | **1.4997** | **0.6307** | 0.2665 / 0.4512 | **0.5525 / 0.9600** | **1.657°** | **0.2062** | 0.465 / **0.963** | **80.5%** |

All improvements held on every individual test day (NLL: `1.792→1.363`, `2.134→1.639`, `2.009→1.573`; 95% coverage: `0.885→0.965`, `0.850→0.958`, `0.873→0.962`).

## Experiment 3 · Track 2 KL-Regularized PPO in 500 Hz MuJoCo
### Phase 3A · 3-Point KL Ablation (completed 01:41 MST)
100 iterations each (`250k` 5 Hz steps = 13.9 h of real 500 Hz MuJoCo skiing per arm), initialized from `bc_v2_h1/actor.pt`, strictly `TRAIN`-date starts (`461` valid launches, `VALIDATION` untouched), `critic_warmup=5`, zero `screen()` heuristic:

| Policy | KL coef | Final KL | Pure-NN Clear (New) | Pure Flags | Pure BM (Clear) | Pure Strachan | Pure Speed / Radius / Dur | Guarded-4m Clear (Ovr) | Guarded BM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bc_v2_h1` (BC init, iter 0) | ∞ | 0.000 | 56 / 104 (44/84) | 9,432 | 8 / 12 (0) | 0 / 12 | 10.31 m/s · 132.8 m · 6.0 s | 88 / 104 (1,112) | 8 / 12 (7) |
| `ppo_kl050` (strong KL) | 0.50 | 0.013 | 60 / 104 (56/84) | 7,980 | 8 / 12 (1) | 2 / 12 | 10.28 m/s · 120.9 m · 6.0 s | 92 / 104 (1,084) | 8 / 12 (8) |
| `ppo_kl015` (moderate KL) | 0.15 | 0.052 | 60 / 104 (52/84) | 7,200 | **8 / 12 (6)** | **8 / 12** | 10.44 m/s · 162.5 m · 6.0 s | **96 / 104 (1,052)** | 8 / 12 (8) |
| `ppo_kl000` (pure RL, it=100) | 0.00 | 1.065 | **68 / 104** (56/84) | **4,840** | 8 / 12 (0) | 0 / 12 | **11.84 m/s · 85.5 m · 4.0 s** | 92 / 104 (**792**) | 8 / 12 (8) |

Key findings from Phase 3A:
1. Even in our very first RL ablation, `ppo_kl015` jumped from **0/12 → 6/12 zero-flag pure-NN Black Mountain finishes**, **0/12 → 8/12 pure-NN Strachan finishes**, and **96/104 guarded clear** (only 7.1% overrides).
2. `ppo_kl000` hit **80/104 pure-NN clear at iter 40** (`kl=0.49`), cut flagged frames in half (9,432 → 4,840), slashed guarded overrides by **75%** (3,194 → 792 = 5.4%), and restored human-like speed (**11.84 m/s** vs recorded 12.24 m/s), balanced turns (24/44 left), and tighter carving (**85.5 m radius, 4.0 s duration** vs BC's 133 m / 6.0 s) — BEFORE over-drifting at `kl > 1.0` after iter 40.
3. Diagnosis for Phase 3B:
   - **KL sweet spot** is `0.02–0.05` (letting `kl_bc` settle around `0.25–0.50` — where `ppo_kl000` hit 80/104 — without drifting past `1.0`).
   - **Physical clearance margin:** `4.0 m` warning radius is only `0.33 s` at 12 m/s (shorter than ski turning radius `v^2/g ≈ 15 m`). Widening smooth clearance shaping to `7.0 m` (`-0.04 * max(0, 7 - clear)^2`) + stronger `hit_penalty = 12.0` gives realistic turning lead time!
   - **Exact left-right symmetry loss:** adding `sym_coef * ||mu(mirror(s)) - mirror(mu(s))||^2` prevents directional drift during RL (fixing `ppo_kl015`'s 0/8 left imbalance).

### Phase 3B · 7m Clearance Margin + Symmetry Regularizer + 160 Iters (completed 03:25 MST)
160 iterations (`400k` 5 Hz steps = 22.2 h of real 500 Hz MuJoCo skiing per arm), `clear_margin=7.0`, `clear_coef=0.05`, `hit_penalty=12.0`, `stop_penalty=6.0`, `sym_coef=0.15`, `max_seconds=45.0`:

| Policy | KL coef | Final KL | Pure-NN Clear (New) | Pure Comp | Pure Flags | Pure BM (Clear) | Pure Speed / Radius / Dur | Guarded-4m Clear (Ovr) | Guarded BM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppo_v2_kl006` | 0.06 | 0.138 | 80 / 104 (64/84) | 104/104 | 5,132 | 1 / 12 (0) | 10.18 m/s · 102.5 m · 6.0 s | 92 / 104 (812, 5.6%) | 8 / 12 (8) |
| `ppo_v2_kl003` | 0.03 | 0.259 | 80 / 104 (64/84) | 92/104 | 4,516 | 8 / 12 (0) | 10.60 m/s · 95.0 m · 6.0 s | 92 / 104 (**628, 4.2%**) | 8 / 12 (8) |
| **`ppo_v2_kl000`** | 0.00 | 1.050 | **88 / 104 (68/84)** | **104/104** | **3,628** | **8 / 12** (4 runs ≤6 flags!) | **11.57 m/s** · 118.2 m · 5.0 s | 92 / 104 (760, 5.1%) | 8 / 12 (8) |

Key breakthroughs in Phase 3B:
1. **`ppo_v2_kl000` (100% pure neural net, zero `screen()`, zero `Planner` guard!) achieved 88 / 104 clear (68 / 84 new starts) and 104 / 104 completion** — beating `terrain_only` (76/104) by +12, the filmed hybrid (75/104) by +13, and even the guarded 3,718-window v1 hybrid (86/104) by +2, while cutting pure-NN flagged frames by **−84.4%** (23,286 → 3,628)!
2. With the optional 4 m guard, overrides plunged by **−80.3%** on `ppo_v2_kl003` (`3,194 → 628`, only **4.2%** of ticks!) and **−76.2%** on `ppo_v2_kl000` (`760`, 5.1%), both hitting **92/104 clear** and **8/12 clear BM**.
3. **Why KL pinned speed at ~10.3 m/s:** `bc_v2_h1` learned `std = [0.313, 0.119]`, so KL penalized speed deviations 7× harder than steering deviations! Because the 3,718-window BC median was 10.3 m/s (due to Slopes's 0.5 Hz slow-terrain sampling), KL kept `kl=0.03/0.06` locked slow while `kl=0.00` returned to human-like **11.57 m/s** (recorded: 12.24 m/s) and balanced carving (`32/52` left).
### Phase 3C · 3-Seed Verification (`kl=0.01` vs `kl=0.00`, completed 06:17 MST)
Three independent PPO training seeds (`2028, 2029, 2030`) at 160 iterations each (`400k` 5 Hz steps = 22.2 h of MuJoCo skiing per seed), strictly `TRAIN`-date starts:

| Policy (3 seeds) | Pure-NN Clear (mean ± SD) | Pure New Starts (/84) | Pure Comp | Pure BM Arrived (Base-Clr / Coast-Clr) | Pure Strachan | Pure Speed / Radius | Guarded-4m Clear (Ovr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kl=0.00` (2028, 2029, 2030) | 77.3 ± 15.1 / 104 (88, 60, 84) | 60.0 (68, 48, 64) | 100.0 (104, 104, 92) | 8.0 / 12 (**7.3** / 2.3) | 0.0 / 12 | 10.95 m/s · 98.9 m | 85.3 / 104 (772, 5.2%) |
| **`kl=0.01` (2028, 2029, 2030)** | **78.7 ± 4.6 / 104** (76, 84, 76) | **69.3** (68, 72, 68) | **104.0** (104, 104, 104) | **8.0 / 12** (4.3 / 4.3; s2028: **8/8!**) | **2.0 / 12** (s2028: 6/12) | **11.08 m/s** · 101.2 m | **90.7 / 104 (719, 4.9%)** |

Key multi-seed findings:
1. **Gentle KL regularization (`kl=0.01`) cuts cross-seed variance by 3.3×** (`±4.6` vs `±15.1`), guarantees **104/104 completion on every seed**, boosts unseen new-start pure-NN generalization by **+9.3 runs** (`69.3` vs `60.0 / 84`, beating every guarded v1 model on unseen starts *without any guard!*), and pushes guarded-4m clear to **90.7/104** with only **4.9% overrides** (−77.5% vs v1).
2. **`ppo_v2_kl001_s2028` (100% pure NN, zero `screen()`, zero `Planner` guard)** achieved **8/12 zero-flag Black Mountain descents even through full coast to stop** (8/8 viable launches!) and **6/12 Strachan arrivals**.
3. **`ppo_v2_kl000` (seed 2028, pure NN)** hit **88/104 clear** (`104/104` complete), **7/12 zero-flag top-to-base BM arrivals**, and **11.57 m/s** speed.

Moving to consolidation, simplification, browser exports, and article updates.
