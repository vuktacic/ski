# ML project roadmap

**Goal — a virtual skier that chooses lines and changes speed like you on new terrain.** The leading proposal is to imitate short trajectories. Turn recognition and performance metrics describe that motion. We can test this before settling on simulator controls.

## Phase 1 — Problem formulation ✅
- [x] Define project objectives
- [x] Identify prediction targets
- [x] Establish feasibility and limitations

## Phase 2 — Exploratory data analysis ✅
- [x] Inspect datasets and sensor availability
- [x] Analyze sampling frequencies and missing data
- [x] Investigate GPS interpolation
- [x] Manually identify turns
- [x] Investigate accelerometer correlations

## Phase 3 — Feature engineering ✅ Initial exploration
- [x] Curvature and turn radius
- [x] Directional persistence
- [x] Acceleration and phone orientation
- [x] Fourier analysis
- [x] Moving averages and filtering
- [x] Numerical differentiation

## Phase 4 — Baseline development
- [x] Implement heuristic turn detector
- [x] Establish evaluation criteria
- [x] Measure precision, recall and timing error
- [x] Check how well GPS interpolation preserves speed and turning on the six phone runs
- [x] Benchmark deterministic reconstruction on masked dense Slopes training days
- [ ] Estimate uncertainty by gap length and retain observed/inferred flags
- [ ] Benchmark short future trajectories against simple motion baselines using past observations only
- [ ] Analyze failure cases
- [ ] Tune baseline hyperparameters

## Phase 5 — Dataset preparation
- [ ] Establish reliable labels
- [x] Define six feature sets for the midpoint comparison
- [ ] Handle missing data
- [x] Assign training, validation and test days
- [x] Normalize and structure training inputs
- [ ] Prevent data leakage

## Phase 6 — Machine learning
- [x] Choose deterministic reconstruction first, probabilistic reconstruction second
- [x] Select model architecture
- [x] Understand loss functions
- [x] Choose equal normalized position and velocity weights
- [x] Cover overfitting, validation and early stopping
- [x] Understand gradient descent and backpropagation
- [x] Cover neurons, activation functions, forward passes and parameter counts
- [x] Cover epochs, mini-batches, Adam and input standardization
- [x] Finalize the validation procedure
- [x] Implement training loop
- [x] Train our first model
- [ ] Investigate overfitting and underfitting
- [x] Tune depth and width at fixed learning rate

## Phase 7 — Evaluation 🚧 WE ARE HERE
- [x] Compare against heuristic baseline on validation days
- [x] Evaluate on simulated gaps on three held-out Slopes days
- [ ] Interpret predictions
- [ ] Analyze feature importance
- [x] Save and verify the selected model
- [ ] Deploy model

## Beyond our first model
- [ ] Individual turn performance metrics
- [ ] Technique classification
- [ ] Interactive 3D mountain reconstruction
- [ ] Skiing physics simulation
- [ ] Imitation learning
- [ ] Virtual skier that skis like you

## Evaluation notes

Travel-direction reversals are an auxiliary diagnostic. GPS extrema are provisional references. Physical edge changes may differ. Slopes lacks phone acceleration and requires separate GPS-only evaluation. Split by whole runs or days before fitting preprocessing or creating overlapping windows. All six phone runs informed exploration. Reserve future recordings for independent testing.

**Current step — Turn detection.** [Review the six phone runs](../artifacts/turns/review.html) with the skier, then move to terrain. [Method and validation comparison](../research/turns.md).

- [x] Compare Cartesian and separate speed/heading interpolation on validation data with the same trained model
- [x] Run and verify [temporal context, elevation/gradient and residual comparisons](../research/reconstruction/controlled.md) on validation only
- [x] Check [coverage and performance at realistic sampling](../research/reconstruction/context.md#coverage-and-sampling-mismatch)
- [x] Train [one mixed-mask residual model](../research/reconstruction/mixed.md) and recheck the sparse failure on matched validation rows and separate phone recordings
- [x] Complete [deterministic reduced grid](../research/reconstruction/grid.md), verify checkpoints and evaluate the locked model

- [x] Check [five deterministic models for residual correlations](../research/reconstruction/probability.md)
- [x] Compare diagonal and full Gaussian models on validation data (30 fits verified)
- [x] Investigate undercoverage of 95% joint regions

- [x] Complete and verify the 186 additional Gaussian fits (216 total)
- [x] Evaluate heading risk and masked GPS reversal recovery
- [x] Export inferred fixes separately for training and validation
- [ ] Review observed-only and assisted turn candidates with the skier

- [x] Calculate same-sign GPS arcs, performance metrics and measurement evidence
- [x] Compare observed-only and assisted candidate counts on validation tracks
