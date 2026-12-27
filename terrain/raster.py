"""One raster frame for every layer: EPSG:3157, 1 m, north-up, pixel-is-area."""

import os

import numpy as np
import rasterio
from rasterio.transform import from_origin

from terrain import BOUNDS, EPSG, NODATA


def write(path, data, nodata=NODATA, **tags):
    data = np.asarray(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.tif")
    size = (BOUNDS[3] - BOUNDS[1]) / data.shape[0]
    with rasterio.open(
        part, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
        dtype=data.dtype, crs=f"EPSG:{EPSG}", transform=from_origin(BOUNDS[0], BOUNDS[3], size, size),
        nodata=nodata, tiled=True, compress="deflate", predictor=3 if data.dtype.kind == "f" else 2,
    ) as out:
        out.write(data, 1)
        out.update_tags(**tags)
    os.replace(part, path)


def read(path):
    with rasterio.open(path) as src:
        if src.crs.to_epsg() != EPSG or tuple(src.bounds) != tuple(map(float, BOUNDS)):
            raise ValueError(f"{path}: not on the environment grid")
        return src.read(1)
