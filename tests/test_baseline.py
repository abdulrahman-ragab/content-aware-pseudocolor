import unittest

import cv2
import numpy as np

from src.baseline.baseline import (
    apply_viridis,
    colorize_viridis,
    prepare_viridis_input,
    render_comparison,
)


class ViridisTests(unittest.TestCase):
    def test_all_intensities_match_opencv_in_rgb_order(self):
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb = apply_viridis(ramp)
        expected_bgr = cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)
        np.testing.assert_array_equal(rgb, expected_bgr[:, :, ::-1])
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb.shape, (16, 16, 3))
        np.testing.assert_array_equal(rgb[0, 0], [68, 1, 84])
        np.testing.assert_array_equal(rgb[-1, -1], [253, 231, 37])

    def test_mapping_is_independent_of_image_range(self):
        first = apply_viridis(np.array([[0, 80, 255]], dtype=np.uint8))
        second = apply_viridis(np.array([[80, 80]], dtype=np.uint8))
        np.testing.assert_array_equal(first[0, 1], second[0, 0])
        np.testing.assert_array_equal(second[0, 0], second[0, 1])

    def test_noncontiguous_input_is_supported(self):
        source = np.arange(24, dtype=np.uint8).reshape(4, 6)[:, ::2]
        np.testing.assert_array_equal(
            apply_viridis(source), apply_viridis(source.copy())
        )

    def test_preprocessing_keeps_pixels_and_split_steps_match_apply(self):
        pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
        prepared = prepare_viridis_input(pixels)
        np.testing.assert_array_equal(prepared, pixels)
        np.testing.assert_array_equal(colorize_viridis(prepared), apply_viridis(pixels))

    def test_invalid_arrays_are_rejected(self):
        for array in [
            np.zeros((2, 2), dtype=np.uint16),
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((0, 2), dtype=np.uint8),
            np.zeros(2, dtype=np.uint8),
        ]:
            with self.subTest(shape=array.shape, dtype=array.dtype):
                with self.assertRaises(ValueError):
                    prepare_viridis_input(array)
                with self.assertRaises(ValueError):
                    apply_viridis(array)

    def test_comparison_panel_shows_original_result_and_fixed_legend(self):
        pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
        rgb = apply_viridis(pixels)
        panel = render_comparison(pixels, rgb)
        self.assertEqual(panel.shape, (104, 512, 3))
        np.testing.assert_array_equal(
            panel[40:44, :6], cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
        )
        np.testing.assert_array_equal(panel[40:44, 256:262], rgb)
        ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
        np.testing.assert_array_equal(panel[54:55, 256:512], apply_viridis(ramp))


if __name__ == "__main__":
    unittest.main()