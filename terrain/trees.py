"""Tree positions and heights from the surveyed canopy height. Run: python -m terrain.trees

A tree is a local maximum of lightly smoothed canopy height. Position and height are
measured. Crown width follows a fixed rule. Buildings and lift hardware taller than
MIN_HEIGHT can be picked up as trees.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from terrain import BOUNDS, NODATA, ORIGIN, OUT
from terrain.raster import read

MIN_HEIGHT = 3.0


def find(canopy, min_height=MIN_HEIGHT):
    """Rows, columns and heights of crown tops. Taller canopy uses a wider search window."""
    h = np.where(canopy == NODATA, 0, canopy)
    smooth = gaussian_filter(h, 0.7)
    top = np.zeros(h.shape, bool)
    for low, high, size in ((min_height, 10, 3), (10, 25, 5), (25, 99, 7)):
        top |= (smooth == maximum_filter(smooth, size)) & (h >= low) & (h < high)
    r, c = np.nonzero(top)
    return r, c, maximum_filter(h, 3)[r, c]


def main():
    ground, canopy = read(OUT / "elevation_1m.tif"), read(OUT / "canopy_height.tif")
    r, c, h = find(canopy)
    ok = ground[r, c] != NODATA
    r, c, h = r[ok], c[ok], h[ok]
    width = np.clip(1.6 + 0.17 * h, 1.8, 8.0)
    x, y = BOUNDS[0] + c + 0.5 - ORIGIN[0], BOUNDS[3] - r - 0.5 - ORIGIN[1]
    trees = np.stack([x, y, ground[r, c] - 0.3, h, width], 1).astype(np.float32)
    np.save(OUT / "trees.npy", trees)
    print(f"{len(trees):,} trees, height percentiles {np.percentile(h, [5, 50, 95, 100]).round(1)}")


if __name__ == "__main__":
    main()
