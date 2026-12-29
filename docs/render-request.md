# Render request, 2026-12-29

Run: **`2024-03-17-10-2037`** using **`ppo_v2_kl001_s2028`** (`guarded_4m`).

Deliver both:
- [x] a quick flyover render
- [x] the path render (the skier's descent)

With the new look: volumetric haze, golden-hour light and long shadows, procedural snow detail,
motion blur, depth of field, subtle camera vibration at high speed, better skier geometry and clothing.

Checkpoint of the old version: git tag `film-v1`. Old film files must stay untouched.

Done 2026-12-29. Files are in `artifacts/forecast/free/overnight/rl/ppo_v2_kl001_s2028/film/2024-03-17-10-2037-guarded_4m/`:
`flyover.mp4` (24 s) and `descent.mp4` (112.8 s), both 1080p60, each with a smaller `-share.mp4` copy.
The dense re-run matched report.json: arrival 90.6 s, 108.75 s, 993.0 m, 264.1 m drop, 2 guard ticks.
Commands: skier/README.md, "Cinematic film and flyover". Code: commits adebc32 and 67e10dd.
