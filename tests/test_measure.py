import unittest

import numpy as np

from wildlife_ruler.measure import measure_length, smooth_centerline
from wildlife_ruler.ruler import LaserPoints, Ruler


class TestMeasureLength(unittest.TestCase):
    def setUp(self):
        self.ruler = Ruler(origin=np.zeros(2), spacing=10, ratio=1, points=np.array([[0, 0], [10, 0]]), direction=np.array([1, 0]), pixels_per_cm=10)
        self.curve = np.array([[0, 0], [0, 30], [40, 30]])

    def test_zero_radius_keeps_the_original_points(self):
        for sigma in [0.0, 0.1, 0.249]:
            with self.subTest(sigma=sigma):
                np.testing.assert_array_equal(smooth_centerline(self.curve, sigma), self.curve)
                self.assertAlmostEqual(measure_length(self.curve, self.ruler, sigma=sigma), 7.0)

    def test_invalid_step_count(self):
        for steps in [0, -1, 1.5]:
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "n_steps"):
                measure_length(self.curve, self.ruler, n_steps=steps)

    def test_invalid_laser_distance(self):
        for distance in [0, -1, np.nan, np.inf]:
            with self.subTest(distance=distance), self.assertRaisesRegex(ValueError, "distance_cm"):
                LaserPoints(distance)
