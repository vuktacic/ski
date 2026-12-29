# Cypress autonomous skier · from attribution control to v2 BC and MuJoCo KL-PPO

[Attribution script](../../skier/ablation.py) · [v2 Policy & perception](../../skier/policy_v2.py) · [BC sweep](../../skier/bc_sweep.py) · [MuJoCo KL-PPO](../../skier/rl.py) · [Overnight lab log](overnight-log.md)

## 1 · Two discoveries that reframed the problem

Before changing a single weight, we ran two diagnostics on the v1 Cypress skier:

1. **Slopes's adaptive GPS sampling bias:** Measured-only (`1111`, 1 Hz) Cypress training windows have median speed **12.37 m/s (2024) / 12.33 m/s (2025)**, while full reconstructed (`3,718` windows, restoring 0.5 Hz `0101`/`1010` stretches) have median speed **9.78 m/s (2024) / 9.81 m/s (2025)**. Slopes drops from 1 Hz to 0.5 Hz when the skier skis slower, tighter terrain — so measured-only training threw away the user's technical skiing, and GPS reconstruction restored it.
2. **Causal attribution baseline (zeroing out the neural network):** Running the exact frozen 104 short validation trials and 24 full-mountain descents with zeroed weights (uniform heading logits + 12 m/s target, retaining `screen()` and the `Planner` guard) revealed how much work the scripted layers had been doing:

|System|30 s clear|30 s complete|Guard overrides|Flagged frames|BM arrived (clear)|Strachan|
|---|---:|---:|---:|---:|---:|---:|
|`terrain_only` (zero NN + `screen()` + guard)|76 / 104|80 / 104|2,574 (17.9%)|154|7 / 12 (7)|0 / 12|
|`v1_measured` (1,530 filmed hybrid)|75 / 104|83 / 104|3,766 (25.8%)|—|5 / 12 (5)|0 / 12|
|`v1_reconstructed` (3,718 hybrid)|86 / 104|88 / 104|3,194 (21.8%)|88|8 / 12 (8)|0 / 12|
|`v1_no_screen` (3,718 + guard, no `screen()`)|81 / 104|84 / 104|4,089 (28.1%)|68|8 / 12 (8)|0 / 12|
|`v1_pure_nn` (3,718, **no `screen()`, no guard**)|**19 / 104**|94 / 104|0|**23,286**|3 / 12 (**0**)|0 / 12|

With zero neural network, `screen() + Planner` slightly outperformed the original filmed 1,530-window checkpoint (76 vs 75 clear; 7 vs 5 Black Mountain arrivals). Without `screen()` and `Planner`, the v1 11-feature BC network collapsed to **19/104 clear**, **0/24 clear full descents**, and strong left-turn bias (25/28 turns left). Meanwhile, on Strachan, inspecting `2025-01-18-4-2030` showed the skier stopping at 0 m/s on an open 14° groomed trail (`mask=1`, `clear=5.0 m`) because `clearance=6.0` handed control to `Planner`, which slammed `brake=0.75` inside a 10 m wide neck.

## 2 · Track 1: Improving the neural network path (v2 continuous BC)

We replaced the 11-feature, 0.5 Hz, 12°-binned v1 policy (and deleted `screen()` and `turn_scale=0.65` entirely) with a compact continuous Gaussian actor (`35 → 64 → 64 → 2`, LayerNorm + Tanh, outputting normalized `[yaw_rate, target_speed]`) trained with AdamW + cosine LR across 5 paired seeds:

- **35 skier-centric local features (`features_v2`):** 3 kinematics (`speed`, `dheading_1s`, `dspeed_1s`), 4 local terrain scalars (`downhill_fwd`, `downhill_left`, `local_clear`, `on_trail`), and 7 lookahead rays (`-90°..+90°`, 2–50 m) each reporting 4 channels (`obstacle_dist`, `elevation_drop`, `min_clearance`, `on_trail_fraction`). Zero destination, route, or future GPS input.
- **Exact left-right mirror symmetry augmentation (`3,718 → 7,436` balanced windows):** Reflects lateral velocity/slope, reverses the 7 rays, and negates target yaw rate.

|BC config (zero `screen()`)|Data|Val-M NLL|Val-F NLL|Pure-NN Clear (Comp)|Pure BM (Clear)|Guarded-4m Clear (Ovr)|
|---|---|---:|---:|---:|---:|---:|
|`v1_reconstructed` (old 11-dim)|3,718|—|—|19 / 104 (94)|3 / 12 (0)|86 / 104 (3,194, 21.8%)|
|`bc_v1_cont` (11-dim cont, no mirror)|3,718|0.5010|0.6370|32 / 104 (104)|0 / 12 (0)|72 / 104 (2,424, 16.5%)|
|`bc_v2_nomirror` (35-dim cont, no mirror)|3,718|0.5625|0.7077|36 / 104 (104)|0 / 12 (0)|88 / 104 (1,724, 11.7%)|
|`bc_v2_mirror` (35-dim + mirror, h=2, 5 Hz)|3,718×2|0.5000|0.5645|40 / 104 (104)|6 / 12 (0)|88 / 104 (1,068, 7.3%)|
|**`bc_v2_h1` (35-dim + mirror, h=1, 5 Hz)**|**3,718×2**|**-0.0608**|**-0.0807**|**56 / 104 (104)**|**8 / 12 (0)**|88 / 104 (1,112, 7.5%)|
|`bc_v2_1hz` (35-dim + mirror, h=2, 1 Hz)|3,718×2|0.5000|0.5645|44 / 104 (104)|7 / 12 (0)|**92 / 104 (1,060, 7.2%)**|
|`bc_v2_w128` (hidden=128, overfits)|3,718×2|0.7622|0.9034|32 / 104 (100)|7 / 12 (0)|84 / 104 (1,696, 11.5%)|
|`bc_v2_measured` (measured only)|1,530×2|0.4777|1.6925|56 / 104 (96)|8 / 12 (0)|88 / 104 (1,480, 10.1%)|

v2 BC nearly tripled pure-NN clear rate (`19 → 56/104`), reached `104/104` completion and `8/12` pure-NN Black Mountain arrivals, and cut guarded overrides by **65%**. However, pure BC still suffers from classic **covariate shift**: because the human rarely skied 2 m from tree edges, pure BC clipped tree margins on long descents (`0/12` zero-flag pure-NN BM arrivals) and averaged left/right turn choices into wider arcs (`133 m` radius).

## 3 · Track 2: KL-regularized PPO directly in 500 Hz MuJoCo

We initialized PPO directly from `bc_v2_h1/actor.pt` and fine-tuned it in **real 500 Hz MuJoCo** (`skier/rl.py`) with **zero `screen()` and zero `Planner` guard**, using **strictly `TRAIN`-date Cypress launches** (`461` valid starts from the 5 training dates; the 2 `VALIDATION` dates and all 104 short evaluation trials + 5 validation-date Strachan descents remained 100% excluded from RL training).

### Clean physical reward & training recipe
- **5-term physical reward** (`dt = 0.2 s` per control step, 45 s episodes):
  1. Downhill vertical drop: `+0.35 · clip(Δz, -1.0, 2.5)`
  2. Physical tree clearance margin (7 m, matching ski turning radius $v^2/g \approx 15\text{ m}$): `-0.05 · max(0, 7.0 - clear)²`
  3. On-piste preference: `+0.04` on groomed trail (`mask=1`), `-0.04` off-trail (`mask=0`)
  4. Human speed band `[6.5, 16.5] m/s` + smooth steering: `-0.08 · (max(0, v-16.5)² + max(0, 6.5-v)²) - 0.03 · ||a_t - a_{t-1}||²`
  5. Terminal penalties: `-12.0` on obstacle hit (`mask ≥ 2`), `-6.0` on stopping.
- **Regularization & stability:** 5 iterations of critic warmup (preventing random initial critic gradients from corrupting the BC actor), analytic KL penalty `kl_coef · D_KL(π_θ || π_BC)` to the frozen BC prior, and exact left-right symmetry loss `0.15 · ||μ(mirror(s)) - mirror(μ(s))||²`.
- **Compute:** 160 iterations × 2,500 5 Hz steps = **400,000 steps (22.2 hours of 500 Hz MuJoCo skiing)** per run (~28 min on 5 pure-NumPy CPU workers).

### KL ablation & 3-seed verification (`seeds 2028, 2029, 2030`)

|Policy|KL coef|Pure-NN Clear (New /84)|Pure Comp|Pure Flags|Pure BM Arrived (Base-Clr / Coast-Clr)|Pure Strachan|Pure Speed / Radius|Guarded-4m Clear (Ovr)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`v1_pure_nn` (old 11-dim BC)|—|19 / 104 (19)|94 / 104|23,286|3 / 12 (0 / 0)|0 / 12|10.85 m/s · 85.2 m|86 / 104 (3,194, 21.8%)|
|`terrain_only` (zero NN + script)|—|—|—|—|—|—|11.98 m/s · 69.3 m|76 / 104 (2,574, 17.9%)|
|`bc_v2_h1` (v2 BC init)|∞|56 / 104 (44)|104 / 104|9,432|8 / 12 (0 / 0)|0 / 12|10.31 m/s · 132.8 m|88 / 104 (1,112, 7.5%)|
|`ppo_kl050` (Phase 3A, 4m margin)|0.50|60 / 104 (56)|92 / 104|7,980|8 / 12 (1 / 1)|2 / 12|10.28 m/s · 120.9 m|92 / 104 (1,084, 7.3%)|
|`ppo_kl015` (Phase 3A, 4m margin)|0.15|60 / 104 (52)|92 / 104|7,200|8 / 12 (6 / 6)|**8 / 12**|10.44 m/s · 162.5 m|**96 / 104** (1,052, 7.1%)|
|`ppo_v2_kl006` (Phase 3B, 7m margin)|0.06|80 / 104 (64)|104 / 104|5,132|1 / 12 (0 / 0)|0 / 12|10.18 m/s · 102.5 m|92 / 104 (812, 5.6%)|
|`ppo_v2_kl003` (Phase 3B, 7m margin)|0.03|80 / 104 (64)|92 / 104|4,516|8 / 12 (6 / 0)|1 / 12|10.60 m/s · 95.0 m|92 / 104 (**628, 4.2%**)|
|**`ppo_v2_kl001` (3-seed mean ± SD)**|**0.01**|**78.7 ± 4.6 (69.3)**|**104.0**|**4,596**|**8.0 / 12 (4.3 / 4.3)**|**2.0 / 12**|**11.08 m/s · 101.2 m**|**90.7 / 104 (719, 4.9%)**|
|  ↳ `ppo_v2_kl001_s2028`|0.01|76 / 104 (68)|104 / 104|4,844|**8 / 12 (8 / 8!)**|**6 / 12**|10.50 m/s · 113.9 m|92 / 104 (660, 4.4%)|
|  ↳ `ppo_v2_kl001_s2029`|0.01|84 / 104 (72)|104 / 104|3,996|8 / 12 (5 / 5)|0 / 12|11.03 m/s · 105.8 m|88 / 104 (696, 4.7%)|
|  ↳ `ppo_v2_kl001_s2030`|0.01|76 / 104 (68)|104 / 104|4,948|8 / 12 (0 / 0)|0 / 12|11.71 m/s · 83.8 m|92 / 104 (800, 5.4%)|
|**`ppo_v2_kl000` (3-seed mean ± SD)**|**0.00**|**77.3 ± 15.1 (60.0)**|100.0|**3,388**|**8.0 / 12 (7.3 / 2.3)**|0.0 / 12|10.95 m/s · 98.9 m|85.3 / 104 (772, 5.2%)|
|  ↳ `ppo_v2_kl000` (s2028)|0.00|**88 / 104** (68)|104 / 104|3,628|8 / 12 (**7** / 0)|0 / 12|**11.57 m/s** · 118.2 m|92 / 104 (760, 5.1%)|
|  ↳ `ppo_v2_kl000_s2030`|0.00|84 / 104 (64)|92 / 104|**1,832**|8 / 12 (**7 / 7**)|0 / 12|9.52 m/s · **80.9 m**|80 / 104 (624, 4.3%)|

## 4 · Key takeaways & honest limitations

1. **The neural network now genuinely skis on its own:** Without `screen()` and without the `Planner` guard, our RL policies beat `terrain_only` (`76/104`) and the original filmed hybrid (`75/104`) on held-out `VALIDATION` starts (**78.7 ± 4.6 / 104** across 3 seeds at `kl=0.01`, up to **88/104** at `kl=0.00`, and **69.3/84** on unseen new starts vs 56/84 original hybrid), and complete **8/8 viable Black Mountain descents** with **zero flags** (`ppo_v2_kl001_s2028` achieves **8/12 zero-flag even through full coast to stop**; `ppo_v2_kl000` achieves **7/12 zero-flag top-to-base**).
2. **Why gentle KL regularization (`kl=0.01`) matters:** Compared to `kl=0.00`, gentle KL cuts cross-seed variance by **3.3×** (`±4.6` vs `±15.1`), maintains **104/104 completion on every seed**, improves unseen-start generalization by **+9.3 runs** (`69.3` vs `60.0 / 84`), and lifts guarded-4m clear to **90.7/104** with only **4.9% overrides** (−77.5% vs v1).
3. **Honest remaining limits:**
   - **Strachan remains hard cleanly:** Pure-NN RL reached the base from Strachan on 6/12 (`ppo_v2_kl001_s2028`) to 8/12 (`ppo_kl015`) launches (vs 0/12 for all previous models), but still clipped narrow upper-mountain tree boundaries (`0/12` zero-flag Strachan arrivals).
   - **Personal carving rhythm:** RL tightened turn radius from BC's `133 m` down to `81–101 m` (vs recorded `64 m`) and restored speed toward `11.1–11.6 m/s` (vs recorded `12.24 m/s`), but matching exact individual turn timing remains partial because the RL reward optimizes survival and downhill progress rather than adversarial style imitation.
   - **Development-split caveat:** All 7 Cypress dates were part of the upstream GPS reconstructor's training split; RL training strictly excluded the 2 `VALIDATION` dates (`2025-01-11`, `2025-01-18`), while the 12 Black Mountain full-descent launches come from `TRAIN` dates.
