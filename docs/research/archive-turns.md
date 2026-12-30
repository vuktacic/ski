# Quality v1 · archive turn review

Interactive review (`internal-docs/artifacts/turns/v1/review.html`) · Per-run summary (`internal-docs/artifacts/turns/v1/runs.csv`) · Arc metrics (`internal-docs/artifacts/turns/v1/arcs.csv`) · Frozen manifest (`internal-docs/artifacts/dataset/v1/manifest.json`) · Quality examples (`internal-docs/artifacts/dataset/v1/examples.html`) · Coverage (`internal-docs/artifacts/dataset/v1/coverage.csv`)

Use python -m signals.archive to regenerate from the frozen SQLite copy. Its digest must match the manifest. No model application is required. The original archive remains separate.

The mask retains 52,813 of 63,297 rows. Slopes assisted uninterrupted moving time in stretches of 12 or more steps falls from 12.88 to 12.64 h. Overlapping 13-fix windows fall from 37,771 to 36,776. Rows with speed outside 5–45 m/s, invalid bearings, duplicate times, velocity mismatch over 10 m/s, speed jumps over 10 m/s², unreliable context or estimated heading risk over 10° are ineligible. Rapid velocity-vector changes and possible ascents are review flags. These exploratory rules can affect genuine aggressive skiing. The frozen copy supports offline analysis only. Never feed future-derived flags to the policy.

| Source and mode | Runs with arcs | Candidates | Bounded | Touch estimates |
|---|---:|---:|---:|---:|
| Slopes observed |231/256|8510|4809|0|
| Slopes assisted |253/256|15468|12501|8969|
| Phone observed |6/6|323|302|0|
| Phone assisted |6/6|324|304|2|

The detector breaks at exclusions and gaps. A bounded arc has a sign reversal at both ends. Counts include open and weak arcs. Reported consistency summaries use bounded arcs only. Arc timestamps start at the first run fix. First and last reference inclusive seq values in the frozen database. Time comparisons use the nearest candidate when none overlaps the selected time. No GPS candidate establishes a physical edge change. Assisted counts differ because coverage and segmentation both change.

Inspect the opening Cypress clip and toggle estimates. Record missed and extra reversals with the skier before treating any candidates as labels. See [original metric definitions](turns.md).

## Runs without assisted candidates

Sun Peaks 2024-03-08 run 1 retained 6 of 59 fixes. Cypress 2024-12-23 run 5 retained 3 of 17. Every excluded fix in these two runs was below the speed threshold. Whistler 2026-04-18 run 16 has no fixes in the frozen dataset. All three remain in the run selector.

## Matched review · 26 December 2026

Five cases (`internal-docs/artifacts/turns/v1/cases.html`) · Per-mask results (`internal-docs/artifacts/turns/v1/midpoints.json`). From root run `.venv/bin/python -m signals.review_cases` then `PYTHONPATH=. .venv/bin/python docs/research/render_cases.py` for this frozen snapshot.

In overlapping measured five-fix Slopes validation windows passing quality v1, remove the middle observation. Send only the four retained fixes to the deployed network. Score the direction entered at the missing slot with the same step rules as the detector. Conditional on a returned prediction, 3,510 windows gave 682 correct-direction reversals, 296 lost, 24 flipped, 186 added and 2,322 unchanged non-reversals. Of recorded reversals where both neighboring heading changes were at least 5°, 328/356 retained direction. Otherwise 354/646 did. The split is descriptive, with no changes to the detector. Quality filtering used complete recordings before masking. Validation days were previously used for model selection. This is a GPS consistency check on isolated two-second gaps, not independent physical validation.

Illustrative cases selected after scoring. At Whistler run 10 on 2025-04-19 the recorded peak at 150 s survives. Run 15 loses the reversal at 221 s. Run 1 on 2026-03-14 gains a reversal at 584 s where the recorded bearing was flat for a step. This may reflect timing. On 2025-04-19 run 2 at 351–363 s, measured bearings span 3° with gaps every other second. Call this steady heading pending terrain. A traverse requires knowing travel relative to the fall line. Phone run 2 at 99.9–108.9 s shows a +21.1°, −3.1°, +17.9° sequence. Skier feedback on case 1 favours three turns, with ambiguity. Case 2 is effectively straight. Retain the original arcs. Neither example establishes a universal cutoff or physical edge timing. Cases 3–5 are GPS diagnostics only.
