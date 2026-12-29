import unittest

import numpy as np

from wildlife_ruler.centerline import get_centerline


class TestCenterline(unittest.TestCase):
    def test_keeps_image_coordinates_and_diagonal_connections(self):
        mask = np.zeros((40, 60), dtype=bool)
        mask[12:17, 30:35] = np.eye(5, dtype=bool)
        np.testing.assert_array_equal(get_centerline(mask), [[12, 30], [13, 31], [14, 32], [15, 33], [16, 34]])

    def test_longest_reachable_pair_wins(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[2, 1:4] = True
        mask[6, 2:8] = True
        np.testing.assert_array_equal(get_centerline(mask), [[6, x] for x in range(2, 8)])

    def test_first_longest_pair_breaks_a_tie(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[4, 1:8] = True
        mask[1:8, 4] = True
        line = get_centerline(mask)
        np.testing.assert_array_equal(line[[0, -1]], [[1, 4], [7, 4]])
        self.assertEqual(len(line), 7)

    def test_no_connected_endpoints(self):
        mask = np.zeros((9, 9), dtype=bool)
        self.assertIsNone(get_centerline(mask))
        mask[2:7, 2:7] = True
        mask[3:6, 3:6] = False
        self.assertIsNone(get_centerline(mask))
