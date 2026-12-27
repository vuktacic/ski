"""Terrain lookup for simulation: height, normal and downhill direction in the local frame.

    ground = Terrain.load()
    ground.height(x, y)      metres above CGVD2013 0, NaN where no survey covers the point
    ground.normal(x, y)      unit vectors (..., 3), x east, y north, z up
    ground.fall_line(x, y)   unit horizontal downhill direction (..., 2)

Heights are bilinear between 1 m cell centres, so normals follow metre-scale bumps.
Load with smooth=N to average over N metres before taking slopes for skiing.
"""

import numpy as np

from terrain import BOUNDS, NODATA, ORIGIN, OUT


def smoothed(z, size):
    """Moving average. Any cell whose window touches a gap becomes a gap."""
    from scipy.ndimage import maximum_filter, uniform_filter

    gap = np.isnan(z)  # the running sum in uniform_filter would spread NaN along whole rows
    out = uniform_filter(np.where(gap, 0, z).astype(float), size, mode="nearest").astype(z.dtype)
    out[maximum_filter(gap, size, mode="nearest")] = np.nan
    return out


class Terrain:
    def __init__(self, z, west, north, cell=1.0):
        """z: north-up array, NaN for gaps. (west, north): outer corner, local metres."""
        self.z, self.west, self.north, self.cell = z, west, north, cell

    @classmethod
    def load(cls, path=OUT / "elevation_1m.tif", smooth=1):
        from terrain.raster import read

        z = read(path)
        z[z == NODATA] = np.nan
        if smooth > 1:
            z = smoothed(z, smooth)
        return cls(z, BOUNDS[0] - ORIGIN[0], BOUNDS[3] - ORIGIN[1])

    def _corners(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        c = (x - self.west) / self.cell - 0.5
        r = (self.north - y) / self.cell - 0.5
        rows, cols = self.z.shape
        inside = (c >= 0) & (r >= 0) & (c <= cols - 1) & (r <= rows - 1)
        ci = np.clip(np.nan_to_num(c), 0, cols - 2).astype(int)
        ri = np.clip(np.nan_to_num(r), 0, rows - 2).astype(int)
        a = np.where(inside, self.z[ri, ci], np.nan).astype(float)
        return a, self.z[ri, ci + 1], self.z[ri + 1, ci], self.z[ri + 1, ci + 1], c - ci, r - ri

    def height(self, x, y):
        nw, ne, sw, se, u, v = self._corners(x, y)
        return (nw * (1 - u) + ne * u) * (1 - v) + (sw * (1 - u) + se * u) * v

    def gradient(self, x, y):
        """dz/dx (east) and dz/dy (north)."""
        nw, ne, sw, se, u, v = self._corners(x, y)
        east = ((ne - nw) * (1 - v) + (se - sw) * v) / self.cell
        north = ((nw - sw) * (1 - u) + (ne - se) * u) / self.cell
        return east, north

    def normal(self, x, y):
        east, north = self.gradient(x, y)
        n = np.stack([-east, -north, np.ones_like(east)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def slope(self, x, y):
        """Steepness in degrees."""
        return np.degrees(np.arctan(np.hypot(*self.gradient(x, y))))

    def fall_line(self, x, y):
        """NaN on exactly flat ground, where there is no downhill."""
        east, north = self.gradient(x, y)
        size = np.hypot(east, north)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.stack([-east / size, -north / size], -1)

    def patch(self, west, south, east, north):
        """Raw cells for a heightfield. Refuses areas with gaps instead of filling them.

        Returns z with row 0 at the SOUTH edge (the MuJoCo hfield row order), and the
        local coordinates of the first and last cell centres.
        """
        c0, c1 = (int(round((v - self.west) / self.cell)) for v in (west, east))
        r0, r1 = (int(round((self.north - v) / self.cell)) for v in (north, south))
        if min(c0, r0) < 0 or c1 > self.z.shape[1] or r1 > self.z.shape[0] or c1 - c0 < 2 or r1 - r0 < 2:
            raise ValueError("patch is outside the terrain")
        z = self.z[r0:r1, c0:c1][::-1]
        if np.isnan(z).any():
            raise ValueError(f"patch has {np.isnan(z).sum()} cells without survey data")
        first = (self.west + (c0 + 0.5) * self.cell, self.north - (r1 - 0.5) * self.cell)
        last = (self.west + (c1 - 0.5) * self.cell, self.north - (r0 + 0.5) * self.cell)
        return z, first, last
