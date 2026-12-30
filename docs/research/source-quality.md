# Slopes source comparison

Interactive review (`internal-docs/artifacts/dataset/source-audit/review.html`) · Matched step outliers (`internal-docs/artifacts/dataset/source-audit/outliers.csv`) · Run inventory (`internal-docs/artifacts/dataset/source-audit/runs.csv`) · All statistics (`internal-docs/artifacts/dataset/source-audit/summary.json`)

Run `python -m dataset.source_audit` from the repository root. The tool reads both original GPS streams and the database in read-only mode. It never runs inference. Results describe agreement between position and velocity, not physical ground truth.

## Match design

Use identical run action boundaries and unique matches within 5 ms in both directions. This recovers millisecond offsets without selecting ambiguous duplicates. Of 49,108 processed fixes and 49,424 raw fixes, 48,709 match (45,180 exactly). Compare adjacent pairs only when both streams have consecutive indices, speeds 5–45 m/s, valid bearings and durations within 0.2 s of the same integer. Mismatch is the norm of displacement divided by elapsed seconds minus mean endpoint velocity, in m/s. Turns and acceleration can raise it naturally. 10 m/s is a diagnostic threshold only. Aggregates include all splits for inspection. No tuning.

## Findings

| Matched sample | Steps | Processed median | Raw median | Processed above 10 | Raw above 10 |
|---|---:|---:|---:|---:|---:|
| 1 s, exact time |21679|0.722|0.635|145|3|
| 1 s, aligned |23508|0.735|0.652|146|4|
| 1 s, both positions agree within 1 m |23270|0.727|0.650|3|3|
| 2 s, aligned |14300|0.644|0.619|125|1|
| 3 s, aligned |203|1.612|1.488|1|0|

Of 48,709 matched positions, 47,532 are identical, 1,041 differ by over 10 m. The median absolute altitude difference is 16.6 m. Avoid mixing altitude sources until vertical references are understood. Of the 146 processed severe 1 s steps, 141 occurred in March 2024. Three were severe in both streams. Raw had the lower median on 145 of 231 runs with matched 1 s steps. Processed won 76, with 10 tied within tolerance. Validation and test had zero severe matched 1 s steps in either stream.

On March 24, 2024 run 10, the processed track moves roughly north with a nearly constant speed of 12.35 m/s and often southward bearing. At 325 s the raw and processed positions differ by 86 m. Raw velocity aligns better with the raw path. Without independent fixes the physical route remains uncertain. In a simulated swap of both endpoints of matched 1 s steps above 10 processed and below 3 raw, 13 of 16 eligible one-second boundary steps were severe after substitution, including three new severe steps. No swap was saved.

## Exposure and recommendation

Across all processed moving 1 s steps, 151 exceeded 10 m/s. Mark both endpoints. 57 of 12,617 Slopes estimates depend on one or more such points among their four inputs. Including severe 2–3 s steps raises this to 152. A separate screen using raw/processed position offsets over 10 m flags 219 estimates. Counts overlap. In the full pool of 185,115 overlapping training targets across the 15 masking patterns, 2,254 had a flagged 1 s endpoint in the input or target. This is exposure before sampling, not a measured training effect. None of the 61,748 validation targets met that screen.

Recommend a reversible review flag on suspect spans and dependent predictions. For an initial measured-only reference, break windows at suspect steps and quantify lost coverage. Review each source around the full span and its joins before considering replacement. Keep altitude separate. Test any policy on development days and check whether conclusions change before retraining. Independent days are required for final claims.
