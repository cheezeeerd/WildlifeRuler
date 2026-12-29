import unittest

import numpy as np
from PIL import Image, ImageDraw

from wildlife_ruler.ruler import IMAGE_SIZE, LaserPoints, RulerNet


class TestRulerInputs(unittest.TestCase):
    def test_preprocess_converts_to_rgb_before_resizing(self):
        # Preprocessing does not need the downloaded model.
        net = RulerNet.__new__(RulerNet)
        image = Image.new("RGB", (120, 60), (100, 150, 80))
        ImageDraw.Draw(image).rectangle((10, 10, 30, 50), fill="black")
        for mode in ("L", "P", "RGBA", "CMYK"):
            with self.subTest(mode=mode):
                source = image.convert(mode)
                tensor, padding, scale = net.preprocess(source)
                expected, _, _ = net.preprocess(source.convert("RGB"))
                np.testing.assert_array_equal(tensor, expected)
                np.testing.assert_array_equal(padding, [0, IMAGE_SIZE // 4])
                self.assertEqual(scale, IMAGE_SIZE / image.width)
                self.assertEqual(source.mode, mode)

    def test_transparent_green_spots_are_not_laser_marks(self):
        image = Image.new("RGBA", (200, 100), "black")
        draw = ImageDraw.Draw(image)
        for x in (30, 170):
            draw.ellipse((x - 3, 47, x + 3, 53), fill=(0, 255, 0, 0))
        detector = LaserPoints(distance_cm=14)
        self.assertTrue(np.isnan(detector.predict(image).pixels_per_cm))
        rgb = image.convert("RGB")
        self.assertEqual(detector.predict(rgb).pixels_per_cm, 10)
        rgb.info["transparency"] = (0, 255, 0)
        self.assertTrue(np.isnan(detector.predict(rgb).pixels_per_cm))

    def test_thin_crop_still_has_a_pixel_after_resizing(self):
        net = RulerNet.__new__(RulerNet)
        tensor, _, _ = net.preprocess(Image.new("RGB", (1, IMAGE_SIZE * 2), "white"))
        self.assertEqual(np.count_nonzero(tensor[0, 0]), IMAGE_SIZE)
