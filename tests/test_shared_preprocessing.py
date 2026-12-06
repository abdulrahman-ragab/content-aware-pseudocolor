from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.shared_preprocessing import discover_pngs, read_grayscale


class SharedPreprocessingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_png(self, relative, array):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(".png", array)
        self.assertTrue(success)
        path.write_bytes(encoded.tobytes())
        return path

    def test_discovery_is_recursive_sorted_and_png_only(self):
        for relative in ["z.png", "nested/b.PNG", "nested/a.png", "notes.txt"]:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        (self.root / "directory.png").mkdir()
        self.assertEqual(
            [path.relative_to(self.root).as_posix() for path in discover_pngs(self.root)],
            ["nested/a.png", "nested/b.PNG", "z.png"],
        )
        self.assertEqual(
            discover_pngs(self.root / "nested" / "b.PNG"),
            [self.root / "nested" / "b.PNG"],
        )

    def test_missing_empty_and_non_png_inputs_raise_errors(self):
        with self.assertRaises(FileNotFoundError):
            discover_pngs(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "No PNG"):
            discover_pngs(self.root)
        non_png = self.root / "image.jpg"
        non_png.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Expected a PNG"):
            discover_pngs(non_png)

    def test_grayscale_round_trip_preserves_pixels(self):
        pixels = np.array([[0, 12, 255], [3, 80, 120]], dtype=np.uint8)
        np.testing.assert_array_equal(
            read_grayscale(self.write_png("source.png", pixels)), pixels
        )

    def test_grayscale_rgb_and_opaque_rgba_preserve_all_intensities(self):
        pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        bgr = np.repeat(pixels[:, :, None], 3, axis=2)
        bgra = np.dstack((bgr, np.full_like(pixels, 255)))
        for name, encoded in [("rgb.png", bgr), ("rgba.png", bgra)]:
            with self.subTest(name=name):
                path = self.write_png(name, encoded)
                with self.assertLogs("src.shared_preprocessing.preprocessing", level="INFO"):
                    decoded = read_grayscale(path)
                np.testing.assert_array_equal(decoded, pixels)

    def test_unsupported_images_are_rejected(self):
        transparent = np.full((3, 4, 4), [80, 80, 80, 255], dtype=np.uint8)
        transparent[0, 0, 3] = 254
        for name, array, message in [
            ("color.png", np.full((3, 4, 3), [0, 1, 0], dtype=np.uint8), "identical RGB"),
            ("color-rgba.png", np.full((3, 4, 4), [0, 1, 0, 255], dtype=np.uint8), "identical RGB"),
            ("transparent.png", transparent, "transparency"),
            ("sixteen.png", np.zeros((3, 4), dtype=np.uint16), "8-bit"),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, message):
                    read_grayscale(self.write_png(name, array))

    def test_corrupt_empty_and_missing_files_are_rejected(self):
        for contents in [b"not an image", b""]:
            path = self.root / "broken.png"
            path.write_bytes(contents)
            with self.assertRaises(ValueError):
                read_grayscale(path)
        with self.assertRaises(FileNotFoundError):
            read_grayscale(self.root / "missing.png")


if __name__ == "__main__":
    unittest.main()