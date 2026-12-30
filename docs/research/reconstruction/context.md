# Context length × learning target

Prediction before scoring: the skier expects context and residual learning to complement each other, and more context might help. Measure both the combined benefit over each individual change and the difference in loss reductions from adding context to each arm. Original Cartesian velocity blend and cubic position as in the previous factorial table. No elevation inputs. Each additional pair of outside fixes supplies elapsed time to its nearest endpoint and velocity in the initial frame. Same eligible four-neighbor windows for every fit. Same loss scales as first model. One seed 2026, 64 × 64 hidden units, patience 15. Test tracks excluded. This simulates isolated missing observations, not successive gaps. Future context is available for offline reconstruction only.

## Results

Rebuilt matched examples using four valid neighbors per side in the same run, 0.8–2.2 seconds between outside fixes. 11,287 training and 3,752 validation windows. Median observed spans are 2, 4, 6, 8 and 10 s. Verified all checkpoints on CPU and tested that perturbing the hidden fix does not change features, and perturbing the fourth neighbor leaves narrower inputs unchanged. Run `.venv/bin/python -m experiments.context.verify` for the table (`internal-docs/artifacts/reconstruction/context/table.html`) and verified.json.

| Fixes per side | Direct loss | Residual loss |
|---|---:|---:|
| 0 | .69623 | .64196 |
| 1 | .60191 | .55946 |
| 2 | .60673 | .54827 |
| 3 | .62022 | .54866 |
| 4 | .60485 | .55991 |

Residual wins at every context length on every validation day. Two neighbors reduce residual loss by .09369 versus .08950 for direct, a small interaction of .00419 on this scale. Three neighbors almost tie two. Relative to zero neighbors, the first gives 88% of the best residual gain. One neighbor had the best median position and speed, two the best median velocity vector and heading. More inputs add parameters, and one seed cannot settle close rankings. No test evaluation.

## Coverage and sampling mismatch

Skier prefers one neighbor to keep more usable data. Run python -m experiments.context.coverage from root. Real 1.8–2.2 s intervals meeting endpoint filters across training and validation days: 11,855. One neighbor each side covers 9,666 and two cover 8,254. Eligible masked training windows 12,491 versus 12,164. Both immediate neighbors spaced >1.5 s in 7,385/9,666 eligible real gaps versus 114/12,491 eligible masked training examples. These are available examples, not the fixed four-neighbor subset used in the sweep.

Run .venv/bin/python -m experiments.context.sparse. Inference only. Select 2,410 matched validation windows with four dense fixes on each side. Supply the saved residual checkpoints with every first or every second surrounding fix, holding endpoints and hidden midpoint fixed. Loss for zero, one and two each side: dense 0.625, 0.536, 0.530. Sparse 0.625, 0.876, 0.801. This is simulated sampling, with overlapping examples and noisy targets. Prefer testing realistic masks before adopting context. No test access or fitting.

## Corrected mask feasibility

The existing reconstruction networks trained exclusively on Slopes. The six phone recordings were used for exploration and mathematical baselines. To mimic continuous 2 s sampling, take seven real fixes at 1 s intervals, expose indices 0, 2, 4, 6 and score index 3. Hide 1 and 5 entirely. Count every overlapping window meeting motion and quality filters, retained intervals 1.8–2.2 s. Run `python -m experiments.context.mask_count` for 9,267 Slopes training windows, 3,071 validation and 932 phone windows (205, 164, 162, 143, 128, 130). Counts are correlated examples, not independent runs. Recommend keeping phone as a separate transfer check initially. No retraining or test evaluation.
