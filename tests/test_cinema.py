import datetime as dt
import unittest

import numpy as np

try:
    from terrain import cinema, figure, landscape, sun
except ImportError as error:  # needs ModernGL as well as the terrain packages
    raise unittest.SkipTest(f"film dependencies missing: {error}")

UTC = dt.timezone.utc


class Sun(unittest.TestCase):
    def test_equinox_noon_is_due_south_at_the_colatitude(self):
        azimuth, elevation = sun.position(dt.datetime(2024, 3, 20, 20, 20, tzinfo=UTC))
        self.assertAlmostEqual(azimuth, 180, delta=1)
        self.assertAlmostEqual(elevation, 90 - sun.LATITUDE, delta=0.5)

    def test_a_ridge_shades_only_what_is_behind_it(self):
        def ridge(x, y):
            return np.where(np.abs(x - 100) < 20, 50.0, 0.0)

        east = sun.direction(90, 10)
        seen = sun.lit(ridge, np.array([[0.0, 0, 0], [200, 0, 0], [-400, 0, 0]]), east)
        np.testing.assert_array_equal(seen, [False, True, True])


class Figure(unittest.TestCase):
    poses = [dict(), dict(lean=0.8, steer=1), dict(lean=-0.8, tuck=1), dict(lean=0.2, plant=-1, breathe=2)]

    def test_limbs_keep_their_length_and_bones_stay_rigid(self):
        b = figure.B
        for pose in self.poses:
            m = figure.skeleton(**pose)
            turn = m[:, :3, :3]
            np.testing.assert_allclose(turn @ turn.transpose(0, 2, 1), np.tile(np.eye(3), (len(m), 1, 1)), atol=1e-9)
            self.assertTrue((np.linalg.det(turn) > 0).all())
            for side in "LR":
                thigh = np.linalg.norm(m[b["shin" + side], :3, 3] - m[b["thigh" + side], :3, 3])
                upper = np.linalg.norm(m[b["fore" + side], :3, 3] - m[b["upper" + side], :3, 3])
                self.assertAlmostEqual(thigh, figure.THIGH, places=6)
                self.assertAlmostEqual(upper, figure.UPPER, places=6)

    def test_positive_lean_moves_the_body_left_with_poles_above_the_snow(self):
        for pose in self.poses:
            m = figure.skeleton(**pose)
            self.assertEqual(np.sign(m[figure.B["head"], 1, 3].round(6)), np.sign(pose.get("lean", 0)))
            for pole in ("poleL", "poleR"):
                tip = m[figure.B[pole]] @ [0, 0, 1.08, 1]
                self.assertGreater(tip[2], 0.02)

    def test_surface_nets_closes_a_sphere_facing_outwards(self):
        axis = np.arange(-1.5, 1.51, 0.1)
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1)
        points, faces = figure.nets(np.linalg.norm(grid, axis=-1) - 1, np.full(3, -1.5), 0.1)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=0.02)
        a, b, c = points[faces].transpose(1, 0, 2)
        self.assertAlmostEqual((a * np.cross(b, c)).sum() / 6, 4 / 3 * np.pi, delta=0.1)
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        self.assertTrue((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())


class Camera(unittest.TestCase):
    def test_shake_is_absent_at_low_speed_and_subtle_at_high_speed(self):
        t = np.arange(0, 20, 1 / 60)
        self.assertTrue((cinema.shake(t, np.zeros(len(t))) == 0).all())
        full = np.abs(cinema.shake(t, np.ones(len(t)))).max(0)
        self.assertTrue((full[:3] < np.radians(0.25)).all() and (full[3:] < 0.03).all())
        self.assertTrue((full > 0).all())


class Landscape(unittest.TestCase):
    def test_tiles_keep_every_cell_once_and_face_up(self):
        x, y = np.meshgrid(np.arange(11.0), np.arange(7.0)[::-1])
        z = 0.1 * x - 0.3 * y
        out = landscape.tiles(x, y, z, np.ones((6, 10), bool), "land", 4)
        area = 0
        for _, points, faces, low, high in out:
            a, b, c = points[faces][:, :, :3].transpose(1, 0, 2)
            up = np.cross(b - a, c - a)
            self.assertTrue((up[:, 2] > 0).all())
            area += up[:, 2].sum() / 2
            np.testing.assert_allclose(points[:, 3:], np.tile(cinema.unit(np.array([-0.1, 0.3, 1])), (len(points), 1)), atol=1e-6)
        self.assertAlmostEqual(area, 60, places=4)

    def test_low_sun_is_warm_and_the_sky_is_blue(self):
        toward = sun.direction(104, 10.5)
        colour, table, _ = landscape.sky(toward, shape=(48, 64), steps=16)
        self.assertGreater(colour[0], 1.8 * colour[2])
        overhead = landscape.sample(table, np.array([0, 0, 1.0]))
        self.assertGreater(overhead[2], 2 * overhead[0])


if __name__ == "__main__":
    unittest.main()
