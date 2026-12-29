import unittest

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from wildlife_ruler.centerline import longest_distance_one_mask, longest_distance_two_masks


class TestMaskEndpoints(unittest.TestCase):
    def test_empty_and_single_pixel_masks(self):
        empty = np.zeros((6, 9), dtype=bool)
        single = empty.copy()
        single[3, 4] = True
        self.assertIsNone(longest_distance_one_mask(empty))
        self.assertIsNone(longest_distance_one_mask(single))
        self.assertIsNone(longest_distance_two_masks(single, empty))
        np.testing.assert_array_equal(longest_distance_two_masks(single, single), [[3, 4], [3, 4]])

    def test_two_points_and_straight_lines(self):
        for points in ([[3, 4], [5, 1]], [[2, 1], [2, 2], [2, 7]], [[1, 5], [2, 4], [3, 3], [4, 2]]):
            with self.subTest(points=points):
                mask = np.zeros((6, 9), dtype=bool)
                mask[tuple(np.array(points).T)] = True
                np.testing.assert_array_equal(longest_distance_one_mask(mask), [points[0], points[-1]])

    def test_two_masks_choose_the_first_pair_in_row_order_on_ties(self):
        left = np.zeros((9, 14), dtype=bool)
        left[1:8, 1:4] = True
        right = np.fliplr(left)
        np.testing.assert_array_equal(longest_distance_two_masks(left, right), [[1, 1], [7, 12]])

    def test_single_mask_keeps_the_endpoint_order_of_the_full_hull(self):
        mask = np.array([[1, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=bool)
        points = np.argwhere(mask)
        hull = points[ConvexHull(points).vertices]
        distances = cdist(hull, hull)
        i, j = np.unravel_index(distances.argmax(), distances.shape)
        np.testing.assert_array_equal(longest_distance_one_mask(mask), [hull[i], hull[j]])

    def test_distances_match_all_pixels(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            mask1, mask2 = rng.random((2, 11, 17)) < 0.2
            points1, points2 = np.argwhere(mask1), np.argwhere(mask2)
            a, b = longest_distance_one_mask(mask1)
            self.assertAlmostEqual(np.linalg.norm(a - b), cdist(points1, points1).max())
            distances = cdist(points1, points2)
            i, j = np.unravel_index(distances.argmax(), distances.shape)
            np.testing.assert_array_equal(longest_distance_two_masks(mask1, mask2), [points1[i], points2[j]])
