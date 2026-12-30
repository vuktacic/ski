# Pre-build audit · 2026-12-26

Historical snapshot before inference. [Current delivery](dataset.md). Read-only source inventory. Slopes run manifest (`internal-docs/artifacts/audit/slopes-inventory.csv`) counts GPS.csv rows inside Slopes Run actions, using the original split and time bounds. A gap is an adjacent step over 1.2 s, including stationary time. Duplicate times count adjacent equal timestamps. Counts say nothing about positional accuracy.

| Split | Days | Sessions | Runs | GPS fixes | Equal times | Gaps | Existing estimates | Runs with estimates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train |14|15|176|31838|43|17642|8060|172|
| Validation |3|3|38|8282|1|3796|2206|38|
| Test |3|3|42|8988|0|3638|None generated|0|
| Total |20|21|256|49108|44|25076|10266|210|

One test run has no GPS rows. Whistler Blackcomb has 152 runs, Cypress Mountain 71 and Sun Peaks 33. Two sessions share a date. Existing estimate files matched the train/validation source run order and date labels at audit time. They use positional indices. Joining future exports requires identity and timestamp checks. The test split was inventoried only in this audit. No model was applied. Six separate Android recordings contain 1,571 LocationGps observations, alongside acceleration and other sensors.

The original project brief covers reconstruction, turn detection and metrics, technique feasibility, 3D terrain and imitation. Research outputs exist for reconstruction. The enriched dataset and archive-wide turn review are missing. The six-run review is the phone prototype. The only previous Slopes turn comparison used validation tracks. The terrain work is a source survey. No terrain pipeline, simulator or learned skier has been delivered.

Use tracked Python modules for active development. Older scripts under internal-docs are archival snapshots, including code hashed in saved experiment manifests. Preserve them and their associated data. Current commands live in the repository README. The archived commit script was a one-time staging aid and must not be rerun.
