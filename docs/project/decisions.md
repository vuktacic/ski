# Decisions and unresolved questions

## Current scope

The [introductory roadmap](../checklist.md) supersedes earlier ambitions for general route selection. The deliverable is a short video of repeated predictions driving a basic virtual skier on one open section. Keep the existing physics as a teaching tool. Use measured observations for the first experiments. Leave further reconstruction, terrain and simulation research optional. Learn ACT, diffusion policies and reinforcement learning separately on the SO-101.

## Earlier decisions and data constraints

- Free skiing. The skier chooses its own route at junctions using terrain and past motion. No supplied destination, prescribed trail, fixed compass goal or future GPS. The existing scripted controllers retain their starting heading as a baseline. Track blocked and unknown terrain separately from stylistic similarity. GPS separation is diagnostic only. Compare speed, turning rhythm and line preferences on comparable terrain.

- Source archives remain unchanged. Ignore private data, notebooks, generated reports and checkpoints in Git. Make focused unsigned commits and push tracked code. Keep long training in separate threads when requested.
- Train, validation and test splits are by day (14/3/3). Testing the deterministic model consumed the three original test dates. The probabilistic grid used validation. Final claims require independent future data. The six phone recordings were explored in conservative fog skiing.
- Deterministic B+ 2 × 128 improved velocity and hurt median position relative to interpolation. The probabilistic candidate is A+ 3 × 128 full covariance, seed 2028, selected by median validation loss within the winning architecture. It estimates horizontal corrections using one neighbour per side in supported 2–3 s gaps. No new training planned.
- Treat angular uncertainty as a ranking signal. The candidate’s 95% joint region covered 87.0% on validation. Consecutive inferred fixes do not constitute independent observations or a coherent sampled trajectory.
- Signed curvature gives candidate direction. Integrate within same-sign intervals for swing. Keep small corrections with evidence. Noise, traverses and phone placement matter. GPS extrema cannot validate physical edge changes.

- The [dataset contract](dataset.md) uses SQLite. All splits processed with frozen weights. Keep duplicates and break windows at them. One phone estimate is exploratory.

- [Quality v1](../research/archive-turns.md) is frozen for offline review. Retain original fixes and mark exclusions in a separate database.

- The deliverable is a video of autonomous skiing. Build progressively from a Cypress replay through simple physics and imitation. Keep simulation and rendering separate. Use MuJoCo for two stages only. Start with one rigid body, then stop at a simplified skier with skis controlled together. Independent ski control, articulated humanoids and an interactive app are outside scope.

## Earlier questions outside the introductory roadmap

- Reassess the offline mask and choose a minimum useful window for downstream training. Current window counts are diagnostics.
- Decide how inferred labels enter imitation learning. Offline reconstruction uses future endpoints. Evaluate an observed-only baseline and restrict online inputs to data available at the decision time.
- Choose turn grouping, reference labels, simulation controls and objective with the skier. Discuss meaningful decisions before training.

## Deferred

Additional distribution families, post-hoc calibration, large parameter searches and continuous path sampling need a demonstrated downstream benefit. Technique classification depends on labels and observability. No independent proof yet that reconstruction helps imitation.

- Both stages start from desired signed curvature and braking. The low-level controller handles gravity compensation within grip limits. [First plane model](../research/physics.md). Braking priority and coefficients are provisional.

## Stage 2 physics scope

Keep curvature and braking at the planner boundary. Use a rigid ski pair and one torso hinge for the final physics stage. Keep stage 1 for matched comparisons. Evaluate map exposure and movement together so stopping cannot count as successful free skiing. [Evaluation](../research/physics.md)
