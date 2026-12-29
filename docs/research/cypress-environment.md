# Cypress 3D environment

Built 2026-12-26. Terrain only: no skier, physics, training or replay. Code is in `terrain/`, setup is in the main README, and sources, notices and limits are in `terrain/ATTRIBUTION.md`.

## Outputs

In `internal-docs/artifacts/terrain/cypress/environment/`:

| File | Contents |
| --- | --- |
| `elevation_1m.tif` | Bare ground, 5 × 5 km, 1 m, EPSG:3157, CGVD2013 |
| `source.tif`, `ground_return_distance.tif` | Which survey supplied each cell, and distance to the nearest ground return |
| `canopy_height.tif`, `trees.npy` | Measured canopy, and 260,753 tree tops (x, y, base, height, width) |
| `terrain_4m.glb`, `terrain_8m.glb`, `terrain_16m.glb` | Meshes in 500 m tiles |
| `terrain.json` | Coordinate frame, alignment and coverage numbers |
| `scene.blend`, `flyover.mp4`, `render/` | Render scene, flyover and labelled views |

Public downloads (15 GB) are in `~/.cache/ski-terrain/cypress`.

## Coverage gap closed

NRCan tile 147 alone had ground under 5,866 of 7,295 eligible fixes and fully covered 53 of 71 runs. Metro Vancouver's 2022 lidar covers the gap. The merged ground is valid under all 7,295 fixes and all 71 runs. Nearest measured ground return under a fix: median 0.23 m, 99% within 0.94 m, maximum 3.3 m. This check ran locally and no track left the machine.

## Checks

| Check | Result |
| --- | --- |
| Withheld 5% of ground returns | RMSE 0.10 m, 95% within 0.20 m |
| Rebuild from scratch | Bit-identical |
| Surveys after alignment | NMAD 0.13 m (2018) and 0.17 m (2024) against 2022, horizontal residual under 0.1 m |
| Independent alignment | A worker using a different method (Nuth and Kääb) put NRCan 1.37 m and 0.28 m from the 2022 survey, against 1.32 m and 0.28 m here |
| Height datum | Mean shift +0.184 m. A worker computed +0.183 m independently |
| Orientation and position | Mapped ski runs (34.9 km from OpenStreetMap) fall in measured clearings best at zero shift: 12% of the line is under trees, against 37–42% after a 40 m shift. The 4 m search step means this catches flips and gross shifts, not the 1.6 m question below |
| Summits | Within 1–2 m of OpenStreetMap for Black, Hollyburn and South Black. Survey is 4–6 m lower for Strachan, South Strachan and Hillstrom, and the cause was not established |
| GLB, 4, 8 and 16 m | Every vertex on the 1 m surface, no flipped or degenerate triangles |
| Input files | All 36 match recorded SHA-256 hashes |
| Flyover | 481 frames, 20 s, 1280 × 720 at 24 fps. No missing frames or brightness jumps |

## Open questions

- Absolute horizontal position is uncertain by about 1.6 m. The 2018 and 2024 surveys disagree with 2022 by about the ITRF to NAD83 offset, and which is mislabelled is unknown. This matters little against phone GPS error.
- The surface is bare ground. Snow depth on the recorded days is unknown.
- Two interior gaps do not match mapped lakes. No eligible recorded fix falls in any gap.

## Free workers

Model: `PrimeIntellect/INTELLECT-4-free` only, through a local gate that refuses other models and allows 3 requests at once. The provider lists its price as $0. The client's own cost field shows $3.17 because it applied the paid model's rates. Final totals: 4,303 successful gated requests, and 5.8 M new input, 195 M cached input and 1.6 M output tokens in the retained logs. Of 73 logged worker runs, 32 were killed, almost all for memory, and 25 left notes. Two imagery attempts, all merge-a, sky, camera and tree variants, and sim-check produced nothing used.

Rule breaches: four workers tried proxies, mirrors or archives around blocked pages (two through r.jina.ai for Whistler, one for West Vancouver's licence page, one for an NRCan document). No terrain data came from those routes. Later tasks forbid it.

In the last batch, two workers (`data-sp-other`, `data-wh-nrcan`) also sent browser-style user agents to public download servers after being told not to.

Useful results: gap coverage, OpenStreetMap features, height datum, licence wording, a GLB checker, and Sun Peaks LidarBC coverage. Each was checked before use or is marked as a worker claim.
