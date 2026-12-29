# Learning plan

The [engineering roadmap](../checklist.md) tracks deliverables. This page tracks concepts. Start each lesson with one real example. Explain unfamiliar terms as they come up. Discuss one meaningful choice together and handle the implementation in code. Predictions about results are optional.

## Covered in practice

- Coordinate frames, angular wrap, curvature, integration, FFT intuition and smoothing. [Signal notes](../research/turn-baseline.md).
- Features and ablations, masked reconstruction, leakage, data splits, interpolation and residual targets. [Context](../research/reconstruction/context.md).
- MLPs, activation functions, gradients, backpropagation, Adam, early stopping, model selection and seed variation. [Grid](../research/reconstruction/grid.md).
- Variance, covariance, Gaussian likelihood, Cholesky factors, calibration, standardized residuals and angular uncertainty. [Worked example](../research/reconstruction/gaussian.md).

## Four questions for the skier project

1. **Supervised learning.** What is the model allowed to see, and what answer do we want? Look at a GPS record, its hidden future and the error in metres. Compare progress on examples used to learn with progress on separate days.
2. **Temporal modelling.** What can a few seconds of history tell us that a single speed cannot? Start by putting recent measurements side by side in time order. No new network architecture is needed.
3. **Trajectory prediction.** How does predicting several points change the task? Draw a future path and see which parts the model gets right.
4. **Closed-loop execution.** What happens when the model has to live with its previous decisions? Watch the same initial movement with recorded history and simulated history.

Follow the [checklist](../checklist.md) for experiments. After each one, record what changed, what happened and what we learned. Keep advanced robot learning for the SO-101.
