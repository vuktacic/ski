# DEM research for Whistler Blackcomb and Cypress Mountain

Checked 2026-12-25. The goal is terrain reconstruction and local slope / fall-line direction, with the best public bare-earth elevation source available for each ski area. I checked product and project footprints and metadata without downloading the large terrain files.

## Update 2026-12-26: Cypress built, other resorts probed

Cypress now uses Metro Vancouver 2022 and 2024 lidar with NRCan 2018. This replaces the recommendation below to use NRCan alone, which leaves 54% of the resort square empty. See [the environment record](cypress-environment.md).

I sampled the actual rasters, not just index polygons, at named points:

| Point | 1 m or 2 m public lidar (NRCan, LidarBC) | 30 m MRDEM |
| --- | --- | --- |
| Whistler village | Yes, 675 m (2016) | Yes |
| Whistler summit, Roundhouse, Blackcomb Peak, Rendezvous | None. LidarBC lists a 2016 tile here but its cells are empty | Yes |
| Tod Mountain, Sun Peaks village | None. Indexed rasters are empty or absent here | Yes |
| Mount Morrisey (Sun Peaks) | Yes, 1,699 m (LidarBC 2021), southern edge only | Yes |

So neither resort can yet be built at Cypress quality from public downloads. Coverage of the search boxes: Whistler Blackcomb about 10% (valley floor only), Sun Peaks about 10–14% (southern strip only). These two figures are from workers. The point samples above are mine.

**Whistler Blackcomb lead: request the municipality's 2018 lidar.** A worker found a UBC story map (ArcGIS item f6b67be78e134a1e866127f0802b2700) saying the Resort Municipality flew about 380 km² in summer 2018 at an average 20.5 pulses/m², and that the municipality supplied the data. No open download was found, and the story map does not prove both summits are inside. Ask for the ground-classified point cloud or bare-earth DEM, its footprint, coordinate system, height datum and licence. Their map server refuses automated access and we did not work around that.

**Sun Peaks:** the finest full-coverage ground found is federal CDEM at 16 m and MRDEM at 30 m. Fine for scenery, too coarse for skiing. No specific request lead was found.

## US government sources, checked 2026-12-26

- **EarthDEM, 2 m (Polar Geospatial Center, from US-licensed satellite imagery).** Its index lists mosaic tiles over Whistler, Blackcomb, Tod Mountain and Cypress. It is a surface model, so forest height is included, and quality on these slopes is untested. Image strips covering the points: 10 at Whistler and Blackcomb (2015–2024, a few from summer), 2 at Tod Mountain and Sun Peaks village (October 2018 and 2021), 7 at Strachan. Strips can still have cloud gaps there. Downloads here are limited to US federal staff, contractors and federally funded researchers. The open subset has nothing in our three areas.
- **USGS 1 arc-second (about 30 m).** Covers all three. Not an improvement on Canadian 30 m MRDEM. The 1/3 arc-second (about 10 m) tile exists for Cypress and not Whistler. At 2,998 Cypress points it is off our lidar by more than 34 m at 5% of points, so it is not usable for skiing.
- **NASA ICESat-2 and GEDI laser tracks.** Granules cross both resorts. These are sparse spots, useful for checking a height model and not for building one. An Earthdata login is needed.
- **NASA airborne lidar (LVIS, G-LiHT, Airborne Snow Observatory).** No files over either resort.
- **OpenTopography.** No lidar point clouds here. Its rasters are national or global, plus the Canadian lidar mosaic already checked.
- **NOAA coastal lidar.** Its public dataset list has no entry naming British Columbia, Canada, Vancouver or Whistler. This was a name search, not a map query.

## Recommendations at a glance

| Ski area | Best public terrain source | Coverage confidence | Practical note |
| --- | --- | --- | --- |
| Cypress Mountain | NRCan HRDEM 1 m LiDAR DTM, Vancouver Island–Sunshine Coast 2018 project; tiles `1m_utm10_w_1_146` and `1m_utm10_w_1_147` | Verified against the official project footprint over Cypress Bowl; trail edges were not checked one by one | Direct GeoTIFF tiles are available. NRCan also provides slope and aspect rasters for the same tiles. |
| Whistler Blackcomb | RMOW 2018 LiDAR DEM service at 5 m, plus RMOW 1 m contours as a downloadable vector fallback | Municipality extent is published; no downloadable raster footprint was found to prove full coverage of every resort run | The most promising local terrain source is a map service. Contours can be triangulated/interpolated for a local surface, but contour interval is not raster resolution. |

There is no single public bare-earth raster DTM that I could verify covers all of Whistler and Blackcomb’s ski terrain. NRCan’s 1 m `BC-Squamish_2016` DTM covers village/base-area locations, but its official footprint excludes the Whistler Mountain summit and Blackcomb Peak. Cypress has stronger direct 1 m coverage.

## Cypress Mountain

### Recommended: NRCan HRDEM, 1 m LiDAR DTM

The official NRCan HRDEM footprint index shows Cypress Bowl in two 1 m tiles from project **Vancouver_Island_Sunshine_Coast_2018**. This is the strongest verified, downloadable bare-earth source for the ski area.

| Property | Detail |
| --- | --- |
| Product | Bare-earth DTM GeoTIFF; 1 m cell size |
| Survey vintage | Project name 2018; project acquisition period 2018–2019 |
| Coverage | Official footprint intersects Cypress Bowl in tiles 146 and 147. This verifies project/tile coverage, not the exact edge of each individual run. |
| Horizontal CRS | NAD83(CSRS) / UTM zone 10N, EPSG:3157 |
| Vertical reference | Orthometric heights, CGVD2013, EPSG:6647 |
| Slope and fall line | Matching 1 m slope and aspect rasters are provided. Aspect is clockwise from north toward the downhill-facing direction; flat cells may be nodata. |
| Access and terms | Public NRCan download; Open Government Licence – Canada. Attribute as “Contains information licensed under the Open Government Licence – Canada.” |

Direct tiles:

- [DTM tile 146](https://ftp.maps.canada.ca/pub/elevation/dem_mne/highresolution_hauteresolution/dtm_mnt/1m/BC/Vancouver_Island_Sunshine_Coast_2018/utm10/dtm_1m_utm10_w_1_146.tif)
- [DTM tile 147](https://ftp.maps.canada.ca/pub/elevation/dem_mne/highresolution_hauteresolution/dtm_mnt/1m/BC/Vancouver_Island_Sunshine_Coast_2018/utm10/dtm_1m_utm10_w_1_147.tif)
- [Aspect tile 146](https://ftp.maps.canada.ca/pub/elevation/dem_mne/highresolution_hauteresolution/dtm_mnt/1m/BC/Vancouver_Island_Sunshine_Coast_2018/utm10/aspect_dtm_1m_utm10_w_1_146.tif) · [aspect tile 147](https://ftp.maps.canada.ca/pub/elevation/dem_mne/highresolution_hauteresolution/dtm_mnt/1m/BC/Vancouver_Island_Sunshine_Coast_2018/utm10/aspect_dtm_1m_utm10_w_1_147.tif)
- [Slope tile 146](https://ftp.maps.canada.ca/pub/elevation/dem_mne/highresolution_hauteresolution/dtm_mnt/1m/BC/Vancouver_Island_Sunshine_Coast_2018/utm10/slope_dtm_1m_utm10_w_1_146.tif) · [slope tile 147](https://ftp.maps.canada.ca/pub/elevation/dem_mne/highresolution_hauteresolution/dtm_mnt/1m/BC/Vancouver_Island_Sunshine_Coast_2018/utm10/slope_dtm_1m_utm10_w_1_147.tif)
- [NRCan HRDEM catalogue and coverage links](https://open.canada.ca/data/en/dataset/957782bf-847c-4644-a757-e383c0057995) · [official HRDEM LiDAR footprint layer](https://maps-cartes.services.geo.ca/server_serveur/rest/services/NRCan/coverage_HRDEM_en/MapServer/2)

The tiles can be sizable. The NRCan Data Cube also offers cloud-optimized data for range requests, so a workflow can crop the Cypress area instead of downloading a whole project mosaic.

### Local point-cloud alternatives and cross-checks

| Source | What it provides | Coverage and metadata | Access |
| --- | --- | --- | --- |
| Metro Vancouver, **West Vancouver Area Bare Earth LiDAR 2022** | Bare-earth LAS point cloud; build a DTM from ground-classified points. No raster cell size is published. | Nine flight missions, 2022-04-04 to 2022-09-27; BC LiDAR Quality Level 3. LAS CRS EPSG:3157; vertical datum CGVD28GVRD2018. The item is for the West Vancouver area, but its public metadata does not certify individual ski-run boundaries. | [Official dataset page](https://open-data-portal-metrovancouver.hub.arcgis.com/datasets/metrovancouver::west-vancouver-area-bare-earth-lidar-2022) · [direct archive](https://metrovancouver.maps.arcgis.com/sharing/rest/content/items/667c20da2d5242edb410b30189d06f8c/data), about 2.3 GB · [Metro Vancouver Open Government Licence](https://open-data-portal-metrovancouver.hub.arcgis.com/pages/Open%20Government%20Licence). |
| District of West Vancouver, **LIDAR 2018 – Bare Earth** | Bare-earth LAS point cloud; build a DTM from the points. No raster cell size or point density is given on the item page. | 2018 data, page record created 2019-10-16; EPSG:26910 (NAD83 / UTM zone 10N), CGVD28. A [2021 provincial/local-government inventory](https://www.ubcm.ca/sites/default/files/2021-08/2021-05FloodplainMapsInventory.pdf#page=60) lists the 2018 West Vancouver LiDAR as covering the entire municipality, which includes Cypress Mountain. | [Official data item and index attachment](https://mapping.westvancouver.ca/OD/dbo_OPENDATA_FILES_view.php?editid1=9) · 2.6 GB · Open Government Licence – West Vancouver. Required attribution: “Contains information licensed under the Open Government license - West Vancouver.” |

The District also publishes a [2018 LiDAR hillshade](https://mapping.westvancouver.ca/OD/) and 1 m contours. The contours are useful for checking or interpolating terrain, but are not a bare-earth raster. Its open-data portal lists the full-municipality 2018 contour layer and LAS products; see the [West Vancouver Open Government Licence](https://mapping.westvancouver.ca/OD/Open_Government_License_West_Vancouver-final.pdf).

### Other nearby 1 m indexes

LidarBC’s public DEM index returns 2016/2019 records in the broader Cypress search area, including BCGS tile IDs `092g034`, `092g035`, `092g044`, and `092g045`. Index polygons are map-grid records and do not by themselves prove a raster has elevation values across the resort. Prefer the NRCan 2018–19 footprint and direct tiles above for full-area reconstruction. The general portal terms are [Open Government Licence – British Columbia](https://www2.gov.bc.ca/gov/content/data/open-data/open-government-licence-bc); check project-specific metadata before reusing a LidarBC file.

## Whistler Blackcomb

### Best local source: RMOW DEM 2018 service

The Resort Municipality of Whistler publishes a **5 m × 5 m DEM made from 2018 LiDAR** as a map service. The service is described as representing the municipality, making it the best local candidate for full Whistler/Blackcomb terrain among the public sources found.

- [RMOW DEM 2018 Colour item](https://www.arcgis.com/home/item.html?id=365b82b1e1934d6b8d2940598b45c183)
- [MapServer endpoint](https://webmap.whistler.ca/server/rest/services/Imagery/DEM_2018_Colour/MapServer)

This is published as a colour map service, not as a clearly documented raw DTM download. The public item does not expose the underlying vertical datum or a raw-raster download link. Treat it as a service for visualization or a candidate terrain source until its downloadable/exportable data and metadata are confirmed.

### Downloadable RMOW contours

RMOW’s **Contours 1m** layer is described as contours covering the full municipal boundary and derived from DEM/LiDAR. This offers fine contour spacing for building an approximate TIN or interpolated raster across the municipality.

- [RMOW Contours 1m item](https://www.arcgis.com/home/item.html?id=651c2b27aa074dada01a55e34c0645c4)
- [RMOW Open Data Portal](https://portal-rmow.opendata.arcgis.com/)

The contour interval is 1 m; that does not mean the data is a 1 m raster. The public item does not identify source vintage, horizontal CRS, or vertical datum. RMOW’s [open-data terms](https://www.whistler.ca/municipal-services/maps-and-data/map-terms-of-use-and-support/) use its Open Government Licence and require source attribution.

### Partial high-resolution DTM: NRCan HRDEM `BC-Squamish_2016-1m`

NRCan provides a LiDAR-derived 1 m DTM and official footprint for `BC-Squamish_2016-1m`:

- [DTM cloud-optimized GeoTIFF](https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-lidar/BC-Squamish_2016-1m-dtm.tif)
- [official STAC item and footprint](https://datacube.services.geo.ca/stac/api/collections/hrdem-lidar/items/BC-Squamish_2016-1m)

It is 2016 data, output in Canada Atlas Lambert (EPSG:3979) with CGVD2013 heights. The source report gives a target point density of 8 points/m² and 7.8 cm non-vegetated vertical accuracy at 95%. The footprint reaches Whistler village/base-area locations, but does not cover the Whistler Mountain summit or Blackcomb Peak. Use it only for partial terrain or a cross-check, not as the whole resort surface. HRDEM is under [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).

### LidarBC DEM tiles near Whistler: do not infer alpine coverage from the index alone

The LidarBC 1 m DEM index lists `092j005`, `092j006`, and `092j016` for the broader Whistler area:

- [092j005](https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2016/dem/bc_092j005_xl1m_utm10_170601.tif)
- [092j006](https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2016/dem/bc_092j006_xl1m_utm10_170601.tif)
- [092j016](https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2016/dem/bc_092j016_xl1m_utm10_170601.tif)
- [LidarBC public index service](https://services6.arcgis.com/ubm4tcTYICKBpist/arcgis/rest/services/LiDAR_BC_S3_Public/FeatureServer)

These index hits do not establish full resort coverage. Header-only checks of the downloadable GeoTIFFs show partial raster footprints, and the 2016 DEM raster for `092j006` does not reach Whistler Mountain’s summit. The index records describe the 1 m spacing and UTM zone 10 product; use the file metadata and spatial footprint before mosaicking or deriving fall lines. The project-specific 2016 usage terms may be more restrictive than the portal’s general open-data terms, so check the accuracy report or file metadata.

## Coarser fallback data

| Dataset | Resolution and reference | Use |
| --- | --- | --- |
| NRCan MRDEM DTM | 30 m, Canada-wide; Canada Atlas Lambert EPSG:3979, CGVD2013 | Continuous baseline and broad slope/aspect only; too coarse for detailed runs, lips, or small terrain features. [Official catalogue / access](https://open.canada.ca/data/en/dataset/18752265-bda3-498c-a4ba-9dfe68cb98da) |
| BC TRIM Gridded DEM | 25 m; NTS 250k blocks `92J` (Whistler) and `92G` (Cypress). BC describes coordinates in NAD83 and elevations in metres above mean sea level; legacy specifications refer to CGVD28. | Free provincial fallback. Select the block in the [Base Map Online Store](https://a100.gov.bc.ca/ext/mtec/public/products/). Use only for broad terrain where local LiDAR is unavailable. |
| CDED / TRIM-derived DEM | About 0.75 arc-second north–south spacing (roughly 20–25 m); NAD83, CGVD28. | Free downloadable fallback. Whistler NTS sheet `092J/02` is available as [west](https://pub.data.gov.bc.ca/datasets/175624/92j/092j02_w.dem.zip) and [east](https://pub.data.gov.bc.ca/datasets/175624/92j/092j02_e.dem.zip) strips. See the [catalogue record](https://open.canada.ca/data/en/dataset/7b4fef7e-7cae-4379-97b8-62b03e9ac83d). For Cypress, select NTS block `092G/06` through the same [BC Base Map Online Store](https://a100.gov.bc.ca/ext/mtec/public/products/). |

## Processing notes

- Build slope and aspect from the bare-earth DTM, not the DSM or a first-return surface. For HRDEM, use its paired slope/aspect products or derive them from the DTM after reprojection/mosaicking.
- Keep vertical datums explicit when joining local sources: Cypress’s 2018–19 NRCan data uses CGVD2013, Metro Vancouver’s 2022 data uses CGVD28GVRD2018, and West Vancouver’s 2018 data uses CGVD28. Do not blend heights without a vertical transformation.
- Whistler’s 1 m contours can support an interpolated surface, but local uncertainty between contours will affect slope and fall-line direction. The RMOW 5 m DEM service should be preferred if the service can be exported with its original data and metadata.
- I inspected public metadata, footprints, and small file-header ranges only; I did not download full terrain datasets.

## Primary source links

- [LidarBC public portal and its Open Government Licence – BC statement](https://www.arcgis.com/home/item.html?id=d06b37979b0c4709b7fcf2a1ed458e03)
- [NRCan HRDEM product specifications](https://download-telecharger.services.geo.ca/pub/elevation/dem_mne/highresolution_hauteresolution/HRDEM_Product_Specification.pdf)
- [NRCan National Elevation Data Strategy and product descriptions](https://prod-natural-resources.azure.cloud.nrcan-rncan.gc.ca/maps-tools-publications/satellite-elevation-air-photos/national-elevation-data-strategy)
- [Metro Vancouver 2022 LiDAR item and processing metadata](https://open-data-portal-metrovancouver.hub.arcgis.com/datasets/metrovancouver::west-vancouver-area-bare-earth-lidar-2022)
- [West Vancouver 2018 bare-earth LiDAR item](https://mapping.westvancouver.ca/OD/dbo_OPENDATA_FILES_view.php?editid1=9)
- [RMOW DEM and contour terms](https://www.whistler.ca/municipal-services/maps-and-data/map-terms-of-use-and-support/)

## Cypress pilot · 2026-12-26

Provisional first resort based on downloadable 1 m data. Tile 147 covers the projected extent of all eligible Cypress v1 points. Tile 146 ends at northing 5470000, south of the tracks. Download the linked 147 DTM as internal-docs/artifacts/terrain/cypress/147.tif and crop with `gdal_translate -projwin 484100 5473400 486700 5470300 147.tif pilot.tif` in that directory. Contains information licensed under the Open Government Licence – Canada.

From repo root run `PYTHONPATH=. .venv/bin/python internal-docs/project/check_cypress.py`. EPSG:4326 to 3157, containing pixel. All 71 runs intersect valid terrain. 53 have data under every eligible fix. 18 have some missing cells (1,429 of 7,295 points overall, including 1,069 of 5,568 measured points). Keep gaps explicit. Across 778 overlapping measured pairs separated by ten measured steps and 9.8–10.2 s, the median absolute difference in elevation change was 2.07 m and p90 was 17.88 m. This is diagnostic only. Check outliers, altitude references and terrain alignment before using slope as a feature. Pilot one fully covered run, then investigate alternative elevation sources for the eastern gap.
