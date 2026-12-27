# Cypress terrain: sources, accuracy and limits

## Required notices

Keep these with the terrain files and with any image or video made from them.

- Contains information licensed under the [Open Government Licence – Metro Vancouver](https://open-data-portal-metrovancouver.hub.arcgis.com/pages/Open%20Government%20Licence).
- Contains information licensed under the [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).

Neither publisher endorses this work. Do not use their logos. The data has been modified: gridded, shifted, merged and meshed.

## What each source supplies

| Source | Used for | Share of ground |
| --- | --- | --- |
| Metro Vancouver, West Vancouver LiDAR 2022, bare earth | Main ground surface | 79.6% |
| Metro Vancouver, Watershed West LiDAR 2024, ground returns | Ground and trees in the north-east | 14.6% |
| Natural Resources Canada, HRDEM 1 m 2018 | Ground outside both Metro Vancouver surveys, alignment check | 5.7% |
| Metro Vancouver, West Vancouver LiDAR 2022, classified | Tree heights | |
| Natural Resources Canada, geoid models CGG2013a and HT2_2010v70 | Height datum conversion | |
| Natural Resources Canada, MRDEM 30 m | Distant scenery in renders only | |

Files, URLs, sizes and SHA-256 hashes are in `sources.json`. MRDEM is revised in place by its publisher, so its crop is not hash-locked. `source.tif` records the source of every ground cell. Where surveys meet, a 20 m band (0.8% of the area) blends the two.

## Coordinates

- 5 × 5 km, 1 m cells, E 483000–488000, N 5469500–5474500.
- Horizontal: EPSG:3157, NAD83(CSRS) UTM zone 10N. North is grid north.
- Vertical: CGVD2013 metres (EPSG:6647). Metro Vancouver heights are published in CGVD28GVRD2018 and were raised 0.17–0.21 m using the two geoid models for standard CGVD28. The publisher says the two versions typically differ by 1–2 cm.
- Local frame: x east, y north, z up, metres, no exaggeration. The origin is E 485500, N 5472000, height 0. GLB files are y-up, so (east, north, up) = (x, −z, y).

## Accuracy

| Check | Result |
| --- | --- |
| Ground coverage | 99.91% of cells. The rest is nodata, not filled in |
| Withheld ground returns (5%, 96,424 points) | RMSE 0.10 m, 95% within 0.20 m |
| 2022 against 2018 after alignment | 0.13 m typical height difference (NMAD), horizontal residual under 0.1 m |
| 2022 against 2024 after alignment | 0.17 m typical height difference (NMAD), horizontal residual under 0.1 m |

The withheld returns test the gridding. They do not test absolute accuracy.

**Horizontal position is uncertain by about 1.6 m.** The 2018 and 2024 surveys were both about 1.3–1.6 m off the 2022 survey in the east–west direction, although all three state the same coordinate system. They were shifted to match 2022. The offset resembles the difference between ITRF and NAD83, but which survey is mislabelled is unresolved. Relative position within the terrain is much better than this.

## Limits

- This is bare ground without snow. Snow depth, grooming, moguls and built features of any ski day are absent.
- The surveys date from 2018, 2022 and 2024. Later earthworks are missing.
- Seven interior gaps total 8,889 m². The largest is 2,210 m². Five match mapped lakes. The two at E 487731 N 5471806 and E 487863 N 5471437 do not. More gaps lie along the outer edge.
- Cells are triangulated between ground returns up to 25 m apart. `ground_return_distance.tif` gives the distance to the nearest return: median 0.6 m, 95% within 2.2 m, maximum 12.5 m. Dense forest is least certain.
- The GLB levels sample the surface every 4, 8 or 16 m, so they smooth small features. Use `elevation_1m.tif` or `terrain.surface.Terrain` for full resolution.

## What is illustrative in the renders

Measured: ground shape, and tree positions and heights inside the 5 km square.

Illustrative: snow cover and surface texture, tree shape, crown width and colour, sky, haze, sunlight colour, the flat covers over ponds and survey gaps, and the forest and snow colours on distant mountains. Some lift towers and buildings may be drawn as trees because the tree finder only sees height.
