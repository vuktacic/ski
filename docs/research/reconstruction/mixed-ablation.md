# Mixed-sampling methodology audit · context size & direct vs. residual

[Experiment script](../../../experiments/mixed/ablation.py) · [Saved JSON summary](../../../internal-docs/artifacts/reconstruction/mixed_ablation/summary.json)

## Audit of the gap

The original feature/target (`experiments/controlled`) and context-length (`experiments/context`) ablations were run **only on dense 1 Hz synthetic masks** (`12,491` train / `4,046` val and `11,287` train / `3,752` val; 1 seed `2026`), where both immediate neighbors sat 1 s away 99.1% of the time. After switching to empirical 15-pattern mixed masking (`masking.py`, dominated by `2–2–2` spacing), both choices (`k = 1` context and residual learning) were carried forward into `experiments/grid`, `experiments/probability`, and `experiments/student_t` without being re-tested on matched mixed-sampling windows.

## Matched mixed-sampling rerun (train/val only, 5 paired seeds 2026–2030)

- **Zero held-out test access:** Only `tracks("train")` (14 days, 176 runs) and `tracks("validation")` (3 days, 38 runs: `2025-04-19`, `2025-12-12`, `2026-03-14`) were read.
- **Zero new architectures:** Reused exact `midpoint.mlp` (`2 × 64` and `2 × 128`), Adam (`lr = 0.001`), batch size `256`, patience `15`, max `100` epochs, and the original 50/50 baseline RMS loss scales (`σ_p = 0.578584 m`, `σ_v = 1.187704 m/s`).
- **Verification:** Invariance checks confirmed `k = 0` and `k = 1` inputs are bit-identical under outer-neighbor perturbations; all 105 checkpoints were reloaded and verified on CPU (`|loss_cpu − loss_gpu| < 1e-4`). `k1grid_k1_residual_cartesian_w64_s2026` reproduced the original `experiments/mixed/train.py` checkpoint (`0.62037`, epoch `63`).

### Study A · Context size × target formulation (matched 57-pattern `k = 2` mixed cohort, `2 × 64`, 5 seeds)

`6,863` gaps/epoch (`6,940` targets/epoch), `170,620` weighted validation queries. Real archive coverage covers `100%` (57/57) of observed `k = 2` patterns on training days.

| Context `k` | Target mode | Val loss (mean ± SD) | Pos med (m) | Vel med (m/s) | Heading med (°) | Epochs to `< 0.70` | Real gap coverage (train + val) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | Cubic + Cartesian | `1.1398` | `0.289` | `0.777` | `2.354` | — | `12,100` (100%) |
| Baseline | Cubic + Polar | `1.1080` | `0.289` | `0.697` | `2.400` | — | `12,100` (100%) |
| `k = 0` | Direct | `0.6930 ± 0.0119` | `0.327` | `0.566` | `1.799` | `72.7` | `12,100` (100.0%) |
| `k = 0` | Residual (Cartesian) | `0.6529 ± 0.0072` | `0.325` | `0.552` | `1.731` | `17.8` | `12,100` (100.0%) |
| `k = 0` | Residual (Polar) | `0.6524 ± 0.0119` | `0.325` | `0.552` | `1.752` | `17.0` | `12,100` (100.0%) |
| `k = 1` | Direct | `0.6780 ± 0.0208` | `0.350` | `0.546` | `1.624` | `56.4` | `10,109` (83.5%) |
| `k = 1` | Residual (Cartesian) | `0.6217 ± 0.0049` | `0.329` | `0.520` | `1.576` | `9.0` | `10,109` (83.5%) |
| `k = 1` | Residual (Polar) | `0.6209 ± 0.0069` | `0.327` | `0.527` | `1.596` | `8.6` | `10,109` (83.5%) |
| `k = 2` | Direct | `0.6637 ± 0.0112` | `0.355` | `0.528` | `1.558` | `61.4` | `8,759` (72.4%) |
| `k = 2` | Residual (Cartesian) | `0.6156 ± 0.0046` | `0.330` | `0.516` | `1.538` | `8.2` | `8,759` (72.4%) |
| `k = 2` | Residual (Polar) | `0.6162 ± 0.0103` | `0.328` | `0.519` | `1.551` | `8.0` | `8,759` (72.4%) |

### Study B · Exact 15-pattern `Grid` mixed cohort (`k = 0` vs `k = 1`, `2 × 64` and `2 × 128`, 5 seeds)

`7,949` gaps/epoch (`8,060` targets/epoch), `61,748` weighted validation queries.

| Width | Context `k` | Target mode | Val loss (mean ± SD) | `2-2-2` loss | `2-3-2` loss | Pos med (m) | Vel med (m/s) | Heading med (°) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `2 × 64` | `k = 0` | Direct | `0.6933 ± 0.0109` | `0.6620` | `1.7594` | `0.330` | `0.566` | `1.819` |
| `2 × 64` | `k = 0` | Residual (Cartesian) | `0.6597 ± 0.0048` | `0.6359` | `1.4653` | `0.327` | `0.560` | `1.788` |
| `2 × 64` | `k = 1` | Direct | `0.6701 ± 0.0189` | `0.6397` | `1.6807` | `0.347` | `0.552` | `1.703` |
| `2 × 64` | `k = 1` | Residual (Cartesian) | `0.6305 ± 0.0065` | `0.6106` | `1.4300` | `0.329` | `0.532` | `1.645` |
| `2 × 128` | `k = 0` | Direct | `0.6768 ± 0.0115` | `0.6448` | `1.7669` | `0.326` | `0.565` | `1.819` |
| `2 × 128` | `k = 0` | Residual (Cartesian) | `0.6476 ± 0.0061` | `0.6254` | `1.3978` | `0.327` | `0.548` | `1.758` |
| `2 × 128` | `k = 0` | Residual (Polar) | `0.6469 ± 0.0039` | `0.6239` | `1.4180` | `0.323` | `0.550` | `1.765` |
| `2 × 128` | `k = 1` | Direct | `0.6625 ± 0.0121` | `0.6297` | `1.6920` | `0.345` | `0.545` | `1.652` |
| `2 × 128` | `k = 1` | Residual (Cartesian) | `0.6133 ± 0.0056` | `0.5960` | `1.3440` | `0.325` | `0.523` | `1.621` |
| `2 × 128` | `k = 1` | Residual (Polar) | `0.6097 ± 0.0027` | `0.5913` | `1.3767` | `0.324` | `0.523` | `1.612` |

## Conclusions

1. **Residual learning is justified (35/35 paired seed wins):** Beats direct prediction on every `k`, both widths, and all three validation days (`−0.029` to `−0.057` loss), cuts seed variance 2–4×, converges ~5× faster, and dramatically improves 3-second gaps (`2-3-2`: `1.692 → 1.344`). Cartesian and Polar velocity anchors tie within seed noise on MSE (`2 × 128` `k = 1`: `0.6133` vs `0.6097`), so retaining the physically unbiased Polar anchor in the final Student-t model is warranted.
2. **`k = 1` context is justified over `k = 0` and `k = 2`:**
   - `k = 0 → k = 1` wins **20/20** paired residual seeds (`−0.029` to `−0.037` pooled loss; `−0.15°` heading, `−0.025 m/s` velocity).
   - `k = 1 → k = 2` adds only `−0.0061 ± 0.0074` (Cartesian, 3/5 seeds) or `−0.0047 ± 0.0144` (Polar, 4/5 seeds) — smaller than cross-seed noise — while dropping eligible real gaps by **13.4%** (`10,109 → 8,759`) and expanding pattern cardinality **15 → 57**. Under 2 s cadence, `k = 1` captures **84–87%** of `k = 2`'s gain.
3. **Important day-level caveat:** On `2026-03-14` (which has ~50% higher baseline velocity error: `1.268` vs `0.842–0.931 m/s`, indicating sharper turn dynamics), `k = 1` had slightly higher mean squared loss than `k = 0` (`0.759` vs `0.707`), while winning decisively on `2025-04-19` (`0.504` vs `0.611`) and `2025-12-12` (`0.554` vs `0.578`).
4. **No change to the final model is warranted:** Both design choices (`k = 1`, residual targets) hold under matched mixed sampling, and the locked Student-t ensemble (`09_kin_d2w128_ens5`) stays unchanged.
