# GPS path reconstruction · mirror equivariance, Student-t heavy tails, and ensembles

[Training code](../../../experiments/student_t/train.py) · [Phase 2](../../../experiments/student_t/phase2.py) · [Locked test evaluator](../../../experiments/student_t/holdout.py) · [Validation summary](../../artifacts/reconstruction/student_t/summary.json) · [Locked 3-day test](../../artifacts/reconstruction/student_t/test.json)

## Motivation

The v1 probabilistic GPS reconstructor (`A3x128_full_2028`) left three concrete, well-defined weaknesses documented in [gps.md](../../portfolio/gps.md):

1. **Undercalibrated tails:** Nominal 95% 4D joint regions contained only **87.0%** of validation points (**87.5%** on held-out test) because Slopes GPS residuals have heavier tails than a multivariate Gaussian.
2. **Broken physical symmetry & raw features:** Ski turns in local `(forward, left)` coordinates are strictly reflection-symmetric across the forward axis, yet v1 trained without mirror augmentation or equivariant inference, and forced a bare ReLU MLP to approximate `atan2` turning rates from Cartesian velocity vectors.
3. **The position paradox:** v1 improved velocity and heading on 15/15 patterns but hurt position median on 15/15 patterns (`0.282 m` vs Cubic Hermite `0.174 m` on test).

## Controlled validation ladder (5 paired seeds 2026–2030)

All experiments used the exact frozen 14-day train / 3-day validation split (`experiments/grid/train.py`), leaving the 3-day test split (`2026-03-28`, `2026-04-04`, `2026-04-18`) untouched until a single winner was locked.

|Model|Change introduced|Val NLL (↓)|ν|Joint MSE (↓)|Pos Med / RMS (m)|Vel Med (m/s)|Heading Med|Cov 50% / 95%|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Cubic + Polar baseline|Analytic spline + polar velocity|—|—|1.1363|0.2941 / 0.5026|0.7047|2.450°|—|
|`01_gauss_v1`|Reproduced `A3x128_full` Gaussian MLP|1.8851 ± 0.0155|∞|0.6226|0.3288 / 0.4872|0.5123|1.599°|0.510 / 0.884|
|`02_gauss_mirror`|+ Exact left-right mirror aug & equivariant eval|1.7718 ± 0.0337|∞|0.5918|0.3221 / 0.4790|0.4977|1.522°|0.536 / 0.900|
|`03_student_t`|+ 4D Multivariate Student-t NLL (1 extra param ν)|1.6489 ± 0.0301|5.58|0.5763|0.3153 / 0.4695|0.4915|1.502°|0.418 / 0.943|
|`04_st_resmlp`|+ Residual MLP (LayerNorm + SiLU) + AdamW + cosine|1.6268 ± 0.0210|5.37|0.5626|0.3172 / 0.4680|0.4851|1.464°|0.408 / 0.947|
|`05_st_polar`|+ Polar velocity residual anchor|1.6258 ± 0.0217|5.35|0.5642|0.3147 / 0.4685|0.4877|1.492°|0.408 / 0.948|
|`06_st_polar_B`|+ Elevation change `dz` (`B`, 14 features)|1.5883 ± 0.0165|5.37|0.5562|0.3117 / 0.4637|0.4791|1.469°|0.391 / 0.942|
|`07_reg_d2w128`|2-block ResMLP + Dropout 0.10 + WD `1e-3` (1-seed / ens5)|1.5676 / 1.5281|5.5|0.5556 / 0.5512|0.311 / 0.464|0.4676|1.431°|0.387 / 0.941|
|**`09_kin_d2w128`**|**+ 4 zero-leakage kinematic features (`turn_angle`, `entry_rate`, `exit_rate`, `accel`) + 5-seed Deep Ensemble**|**1.5625 / 1.5173**|**5.5**|**0.5573 / 0.5510**|**0.312 / 0.466**|**0.4682**|**1.427°**|**0.409 / 0.952**|

Key validation findings:
- **Student-t NLL** replaces the quadratic Mahalanobis penalty $\frac{1}{2}\|L^{-1}e\|^2$ with $\frac{\nu+4}{2}\log(1 + \|L^{-1}e\|^2/\nu)$ (one learnable scalar $\nu > 2$). Learned $\nu \approx 5.4$ both downweights extreme GPS outliers during training and uses exact $F(4, \nu)$ quantiles for 4D uncertainty ellipsoids, lifting 95% coverage from **88.4% → 95.2%**.
- **Elevation (`B`) is now clearly resolved:** With mirror symmetry and Student-t taming variance, adding `dz` beat `A` by >2× seed SD (`1.588 ± 0.017` vs `1.626 ± 0.022`).
- **Why Cubic Hermite midpoint position is hard to beat:** At the exact midpoint $t = T/2$ of a gap $[0, T]$ with fixed endpoint positions and velocities, any symmetric correction to the velocity curve integrates to zero midpoint displacement error. Cubic Hermite's midpoint position error is $O(T^4 x^{(4)})$ — already sitting near the ~20–30 cm GPS noise floor — whereas midpoint velocity error is $O(T^2)$ (curvature-dominated), where the network improves over interpolation by >30%. Shrinking the network's position residual by 50% on validation (`0.5 * net_pos + 0.5 * cubic_pos`) beats Cubic Hermite on *both* median (`0.288` vs `0.294 m`) and RMS (`0.443` vs `0.503 m`), confirming variance on noisy position residuals.

## Single locked 3-day held-out test (`2026-03-28`, `2026-04-04`, `2026-04-18`; 77,727 weighted queries)

Locked validation winner `09_kin_d2w128` (`sha256` recorded in `test.json`) was evaluated once against `Polar`, the original locked deterministic `B2x128_2027`, and the deployed v1 Gaussian `A3x128_full_2028`:

|Model|Test NLL (↓)|Joint MSE (↓)|Pos Med / RMS (m)|Vel Med / RMS (m/s)|Heading Med|Speed Med|Cov 50% / 95%|Top-20% Risk Share (>10° err)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Cubic + Polar baseline|—|1.1855|0.1735 / 0.3584|0.8244 / 1.6743|2.700°|0.2417|—|—|
|Locked deterministic `B2x128_2027`|—|0.6951|0.277 / 0.462|0.606 / 1.030|1.872°|0.217|—|—|
|Deployed `Gaussian_v1` (`A3x128_full_2028`)|1.9415|0.6834|0.2820 / 0.4603|0.5911 / 1.0174|1.805°|0.2130|0.516 / 0.875|70.9%|
|`StudentT_single` (`09_kin_d2w128`)|1.5658|0.6470|**0.2653 / 0.4439**|0.5671 / 0.9976|1.729°|0.2095|0.464 / 0.960|77.6%|
|**`StudentT_ens5` (5-seed Ensemble)**|**1.4997**|**0.6307**|0.2665 / 0.4512|**0.5525 / 0.9600**|**1.657°**|**0.2062**|0.465 / **0.963**|**80.5%**|

Every improvement held on all three individual held-out test dates:
- **Test NLL:** `1.792 → 1.363` (Mar 28), `2.134 → 1.639` (Apr 4), `2.009 → 1.573` (Apr 18) — pooled **−0.442 nats**.
- **95% joint coverage:** `0.885 → 0.965`, `0.850 → 0.958`, `0.873 → 0.962` — eliminating Gaussian undercoverage on every unseen day.
- **Heading-risk ranking:** Top 20% highest-risk predictions now capture **80.5%** of all >10° heading errors (up from 70.9% for Gaussian v1 on test).
