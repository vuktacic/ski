# Ski project

**[GPS-assisted skier retraining and evaluation](research/assisted-skier.md)**

**[Portfolio technical inventory](portfolio/README.md)** · [GPS evidence](portfolio/gps.md) · [Narrative options](portfolio/narratives.md) · [Browser assets](portfolio/browser.md)

**[Phase review](project/review.md)** · **[Master roadmap](checklist.md)** · **[Source inventory](project/audit.md)** · **[Decisions](project/decisions.md)** · **[Learning plan](project/learning.md)**

**[Review all 262 runs](../internal-docs/artifacts/dataset/review.html)** · [Dataset and quality checks](project/dataset.md)

The enriched GPS archive is built and verified. Quality v1 is frozen. [Review all runs with the quality mask](../internal-docs/artifacts/turns/v1/review.html) · [Results and limits](research/archive-turns.md).

**Introductory ML project** — [Roadmap](checklist.md) · [Cypress video](../internal-docs/artifacts/forecast/free/cypress.mp4) · [Autonomy checks](research/free.md) · [Results](research/forecast.md)

## Open a result

| Question | Notes | Interactive result |
| --- | --- | --- |
| What did the detector call a turn? | [Turn metrics](research/turns.md) | [Six phone runs](../internal-docs/artifacts/turns/review.html) |
| How does curvature relate to the path? | [Signal baseline](research/turn-baseline.md) | [Run 2](../internal-docs/artifacts/signals/curvature.html) |
| Which models did we compare? | [Reconstruction studies](research/reconstruction/README.md) | [Deterministic grid](../internal-docs/artifacts/reconstruction/grid/report.html) |
| Can we flag unreliable estimates? | [Probabilistic results](research/reconstruction/probability.md) | [Calibration](../internal-docs/artifacts/reconstruction/probability/reliability.html) |
| What terrain is available? | [DEM source survey](research/terrain.md) | [Cypress simulation](../internal-docs/artifacts/physics/skis/review.html) |
| How well can we predict a path? | [Measured baselines](research/forecast.md) | [Forecast errors](../internal-docs/artifacts/forecast/review.html) |

## Where things belong

- **project/** holds the audit, decisions and learning goals. Update the [roadmap](checklist.md) when a deliverable changes status.
- **research/** holds method notes and findings. Start with the [research index](research/README.md).
- **portfolio/** holds the portfolio audit, narrative options and compact JSON exports.
- **../internal-docs/artifacts/** holds gitignored local inputs, checkpoints, renders and generated files.
- **archive/** holds [historical notes and snapshots](archive/README.md). Current commands live in the [repository guide](../README.md).

[Processed vs raw GPS investigation](research/source-quality.md) · [Interactive comparison](../internal-docs/artifacts/dataset/source-audit/review.html)
