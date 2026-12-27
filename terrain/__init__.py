"""Cypress terrain: actual elevation data merged into one metric environment.

Local frame: x = east, y = north, z = up, metres, no vertical exaggeration.
Local (0, 0, 0) is EPSG:3157 E 485500, N 5472000 at CGVD2013 height 0.
"""

from pathlib import Path

CACHE = Path.home() / ".cache/ski-terrain/cypress"  # public downloads and intermediates
OUT = Path("internal-docs/artifacts/terrain/cypress/environment")
BOUNDS = (483000, 5469500, 488000, 5474500)  # west, south, east, north, EPSG:3157
ORIGIN = (485500.0, 5472000.0)
NODATA = -32767.0
EPSG = 3157
SOURCES = {0: "no data", 1: "Metro Vancouver 2022", 2: "Metro Vancouver watersheds 2024", 3: "NRCan HRDEM 2018"}
