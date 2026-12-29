import unittest

import numpy as np

from wildlife_ruler.carapace import get_back_curve, is_near_edge
from wildlife_ruler.centerline import fill_mask_axis_1


class TestFragmentedMasks(unittest.TestCase):
    def test_gap_needs_a_shared_row(self):
        mask = np.zeros((50, 60), dtype=bool)
        mask[5:20, 5:25] = True
        mask[25:40, 30:50] = True
        expected = mask.copy()
        np.testing.assert_array_equal(fill_mask_axis_1(mask), expected)

    def test_fills_only_the_overlapping_rows(self):
        mask = np.zeros((50, 60), dtype=bool)
        mask[5:30, 5:25] = True
        mask[20:40, 30:50] = True
        mask[1, 1] = True  # A small third component should not prevent filling.
        expected = mask.copy()
        expected[20:30, 25:30] = True
        np.testing.assert_array_equal(fill_mask_axis_1(mask), expected)

    def test_empty_mask_has_no_edge_or_curve(self):
        mask = np.zeros((30, 50), dtype=bool)
        self.assertFalse(is_near_edge(mask, 2))
        self.assertIsNone(get_back_curve(mask))

    def test_cannot_measure_a_missing_cross_section(self):
        for width in (4, 12):
            with self.subTest(width=width):
                mask = np.zeros((40, 150), dtype=bool)
                mask[10:25, 5 : 5 + width] = True
                mask[10:25, 138 - width : 138] = True
                self.assertIsNone(get_back_curve(mask))

    def test_complete_mask_still_has_a_curve(self):
        mask = np.zeros((40, 150), dtype=bool)
        mask[10:25, 5:138] = True
        curve = get_back_curve(mask, n_points=50)
        self.assertEqual(curve.shape, (50, 2))
        self.assertTrue(np.isfinite(curve).all())
