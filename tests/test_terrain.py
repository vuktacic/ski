import unittest

import numpy as np

try:
    from terrain import NODATA
    from terrain.build import align, distance_within, holes, merge, shift, trim_edge
    from terrain.ground import triangulate
    from terrain.mesh import tile_mesh, write_glb
    from terrain.surface import Terrain as Surface, smoothed
    from terrain.trees import find
except ImportError as error:  # terrain has its own environment, see README
    raise unittest.SkipTest(f"terrain dependencies missing: {error}")


def hills(n=400, east=0.0, north=0.0):
    r, c = np.mgrid[:n, :n]
    x, y = c + 0.5 - east, -(r + 0.5) - north
    return (40 * np.sin(x / 23) + 30 * np.cos(y / 31) + 0.2 * x).astype(np.float32)


class Terrain(unittest.TestCase):
    def test_triangulate_samples_pixel_centres_of_a_plane(self):
        rng = np.random.default_rng(1)
        p = rng.uniform((-20, -120), (120, 20), (8000, 2)) + (1000, 5000)
        p = np.c_[p, 0.5 * p[:, 0] - 0.25 * p[:, 1]]
        z, distance = triangulate(p, 1000, 5000, 100)
        r, c = np.mgrid[:100, :100]
        np.testing.assert_allclose(z, 0.5 * (1000.5 + c) - 0.25 * (4999.5 - r), atol=1e-3)
        self.assertLess(distance.max(), 5)

    def test_triangulate_leaves_sparse_ground_empty(self):
        rng = np.random.default_rng(1)
        p = np.c_[rng.uniform((0, -200), (200, 0), (20000, 2)), np.zeros(20000)]
        p = p[np.hypot(p[:, 0] - 100, p[:, 1] + 100) > 30]
        z, _ = triangulate(p, 0, 0, 200)
        self.assertEqual(z[100, 100], NODATA)
        self.assertEqual(z[20, 20], 0)

    def test_shift_moves_content_east_and_north(self):
        z = hills()
        np.testing.assert_allclose(
            shift(z, 3, 2)[10:-10, 10:-10], hills(east=3, north=2)[10:-10, 10:-10], atol=1e-3
        )
        np.testing.assert_allclose(
            shift(z, 1.32, -0.28)[10:-10, 10:-10], hills(east=1.32, north=-0.28)[10:-10, 10:-10], atol=0.03
        )

    def test_shift_never_averages_nodata(self):
        z = hills()
        z[100:110, 100:110] = NODATA
        out = shift(z, 0.4, -0.3)
        self.assertGreater(out[out != NODATA].min(), -100)
        self.assertGreaterEqual((out == NODATA).sum(), 100)

    def test_align_recovers_a_known_offset_with_outliers(self):
        rng = np.random.default_rng(2)
        reference = hills()
        moving = hills(east=-1.3, north=0.3) + 0.17 + rng.normal(0, 0.05, (400, 400)).astype(np.float32)
        moving[rng.random((400, 400)) < 0.05] += 15
        fit = align(reference, moving, np.zeros((400, 400)))
        self.assertAlmostEqual(fit["east_m"], -1.3, delta=0.03)
        self.assertAlmostEqual(fit["north_m"], 0.3, delta=0.03)
        self.assertAlmostEqual(fit["up_m"], 0.17, delta=0.03)

    def test_merge_keeps_primary_and_invents_nothing(self):
        a, b = np.full((100, 100), 10, np.float32), np.full((100, 100), 12, np.float32)
        a[:, 60:] = NODATA
        b[:, 90:] = NODATA
        z, weight = merge(a, b, feather=20)
        self.assertTrue((z[:, :39] == 10).all())
        self.assertTrue((z[:, 60:90] == 12).all())
        self.assertTrue((z[:, 90:] == NODATA).all())
        self.assertLess(abs(np.diff(z[:, :90], axis=1)).max(), 0.11)
        self.assertTrue((weight[:, 90:] == 0).all())

    def test_merge_with_no_overlap_blends_nothing(self):
        a, b = np.full((50, 50), 10, np.float32), np.full((50, 50), 12, np.float32)
        a[:, 25:] = NODATA
        b[:, :25] = NODATA
        z, _ = merge(a, b)
        self.assertEqual(set(np.unique(z)), {10, 12})

    def test_trim_edge_ignores_small_interior_holes(self):
        z = np.zeros((600, 600), np.float32)
        z[:, 400:] = NODATA
        z[100:105, 100:105] = NODATA
        out = trim_edge(z, 60)
        self.assertTrue((out[:, 340:] == NODATA).all())
        self.assertEqual((out[:, :340] == NODATA).sum(), 25)

    def test_strips_match_the_whole_distance_transform(self):
        from scipy.ndimage import distance_transform_edt

        mask = np.random.default_rng(4).random((300, 200)) > 0.002
        expected = np.minimum(distance_transform_edt(mask), 20)
        np.testing.assert_allclose(distance_within(mask, 20, rows=70), expected, rtol=1e-6)

    def test_holes_separates_interior_from_border(self):
        z = np.zeros((50, 50), np.float32)
        z[:5] = NODATA
        z[20:22, 20:22] = NODATA
        found = holes(z)
        self.assertEqual((found["interior_holes"], found["interior_hole_m2"], found["nodata_m2"]), (1, 4, 254))

    def plane(self):
        """50 m square, west edge x=-20, north edge y=30, z = 100 + 0.3 x - 0.4 y."""
        r, c = np.mgrid[:50, :50]
        return Surface(100 + 0.3 * (-19.5 + c) - 0.4 * (29.5 - r), -20.0, 30.0)

    def test_surface_has_no_half_pixel_error(self):
        x, y = np.random.default_rng(5).uniform((-19, -19), (29, 29), (500, 2)).T
        np.testing.assert_allclose(self.plane().height(x, y), 100 + 0.3 * x - 0.4 * y, atol=1e-9)

    def test_fall_line_points_downhill(self):
        ground = self.plane()
        d = ground.fall_line(0.0, 0.0)
        np.testing.assert_allclose(d, (-0.6, 0.8), atol=1e-9)
        self.assertLess(ground.height(*d), ground.height(0, 0))
        self.assertAlmostEqual(float(ground.slope(0, 0)), np.degrees(np.arctan(0.5)))
        self.assertGreater(ground.normal(0.0, 0.0)[2], 0)

    def test_surface_is_nan_outside_and_in_gaps(self):
        ground = self.plane()
        ground.z[25, 25] = np.nan
        self.assertTrue(np.isnan(ground.height([5.5, -30, 0], [4.5, 0, 99])).all())
        with self.assertRaises(ValueError):
            ground.patch(0, 0, 10, 10)

    def test_patch_rows_start_in_the_south(self):
        ground = self.plane()
        z, first, last = ground.patch(-10, -10, 10, 10)
        self.assertEqual((z.shape, first, last), ((20, 20), (-9.5, -9.5), (9.5, 9.5)))
        self.assertAlmostEqual(z[0, 0], ground.height(*first))
        self.assertAlmostEqual(z[-1, -1], ground.height(*last))

    def test_mesh_faces_up_and_leaves_gaps_open(self):
        ground = self.plane()
        ground.z[25, 25] = np.nan
        p, n, t = tile_mesh(ground, np.arange(-10, 11.0, 2), np.arange(-10, 11.0, 2))
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        self.assertTrue((np.cross(b - a, c - a)[:, 2] > 0).all())
        self.assertLess(len(t), 200)
        self.assertFalse(((abs(p[:, 0] - 5.5) < 1) & (abs(p[:, 1] - 4.5) < 1)).any())

    def test_glb_round_trip_keeps_metres_and_axes(self):
        import tempfile
        from pathlib import Path

        import trimesh

        mesh = tile_mesh(self.plane(), np.arange(-10, 11.0, 2), np.arange(-10, 11.0, 2))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.glb"
            write_glb(path, [("tile", mesh)], {"attribution": "test"})
            v = np.asarray(trimesh.load(path, force="mesh", process=False).vertices)
        east, up, north = v[:, 0], v[:, 1], -v[:, 2]
        np.testing.assert_allclose(up, 100 + 0.3 * east - 0.4 * north, atol=1e-4)
        self.assertEqual((east.min(), east.max(), north.min(), north.max()), (-10, 10, -10, 10))

    def test_trees_are_found_at_their_tops(self):
        h = np.zeros((60, 60), np.float32)
        r, c = np.mgrid[:60, :60]
        for top, row, col in ((20, 15, 15), (12, 40, 30), (30, 20, 45)):
            h = np.maximum(h, np.clip(top - 3 * np.hypot(r - row, c - col), 0, None))
        h[50:, 50:] = NODATA
        rows, cols, height = find(h.astype(np.float32))
        self.assertEqual({(15, 15, 20), (40, 30, 12), (20, 45, 30)}, set(zip(rows, cols, height)))


class SmoothingTest(unittest.TestCase):
    def test_gap_only_widens_by_the_window(self):
        r, c = np.mgrid[:20, :30]
        z = (2.0 * r + 3.0 * c + 900).astype(np.float32)
        expected = z.copy()
        z[8, 12] = np.nan
        out = smoothed(z, 5)
        gap = np.zeros(z.shape, bool)
        gap[6:11, 10:15] = True
        np.testing.assert_array_equal(np.isnan(out), gap)
        inner = ~gap
        inner[:2] = inner[-2:] = inner[:, :2] = inner[:, -2:] = False
        np.testing.assert_allclose(out[inner], expected[inner], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
