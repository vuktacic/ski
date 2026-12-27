import unittest

import numpy as np

try:
    from skier.corridors import NODATA, ORIGIN, Terrain, lookup, masks
except ImportError as exc:
    raise unittest.SkipTest(str(exc))


class Corridors(unittest.TestCase):
    def test_layers(self):
        ground = Terrain(np.zeros((60, 60)), 0, 60)
        canopy = np.zeros_like(ground.z)
        canopy[1, 10] = 3
        canopy[2, 10] = NODATA

        def geom(kind, xy):
            return {"type": kind, "coordinates": (np.asarray(xy) + ORIGIN).tolist()}

        line = geom("LineString", [[10, 0], [10, 60]])
        building = geom("Polygon", [[[8, 10], [12, 10], [12, 15], [8, 15], [8, 10]]])
        mask, dist, open_ground = masks(ground, canopy, [line], [building])
        self.assertEqual(mask[1, 10], 2)
        self.assertEqual(mask[2, 10], 3)
        self.assertFalse(open_ground[2, 10])
        self.assertEqual(mask[46, 10], 2)
        self.assertTrue(open_ground[46, 10])
        self.assertEqual(mask[8, 42], 0)
        self.assertEqual(mask[8, 12], 1)
        self.assertEqual(dist[8, 12], 2)
        self.assertEqual(mask[lookup(ground, np.array([[10.5, 58.5]]))][0], 2)

    def test_off_grid_does_not_wrap(self):
        ground = Terrain(np.zeros((10, 10)), 0, 10)
        with self.assertRaises(ValueError):
            lookup(ground, np.array([[-1.0, 5.0]]))
