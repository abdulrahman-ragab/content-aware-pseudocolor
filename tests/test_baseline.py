import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.baseline.baseline import (
    apply_viridis,
    main,
    read_grayscale,
    run_baseline,
    save_rgb,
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
                    apply_viridis(array)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "raw"
        self.output = self.root / "viridis"
        self.input.mkdir()

    def write_png(self, relative, array):
        path = self.input / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(".png", array)
        self.assertTrue(success)
        path.write_bytes(encoded.tobytes())
        return path

    def test_grayscale_round_trip_preserves_pixels(self):
        pixels = np.array([[0, 12, 255], [3, 80, 120]], dtype=np.uint8)
        path = self.write_png("source.png", pixels)
        np.testing.assert_array_equal(read_grayscale(path), pixels)

    def test_rgb_save_preserves_channel_order(self):
        rgb = apply_viridis(np.array([[0, 255]], dtype=np.uint8))
        path = self.root / "saved.png"
        save_rgb(path, rgb)
        decoded = cv2.imdecode(
            np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        np.testing.assert_array_equal(decoded[:, :, ::-1], rgb)

    def test_unsupported_image_formats_are_rejected(self):
        for name, array in [
            ("color.png", np.full((3, 4, 3), [0, 1, 0], dtype=np.uint8)),
            ("alpha.png", np.zeros((3, 4, 4), dtype=np.uint8)),
            ("sixteen.png", np.zeros((3, 4), dtype=np.uint16)),
        ]:
            with self.subTest(name=name):
                path = self.write_png(name, array)
                with self.assertRaisesRegex(ValueError, "grayscale"):
                    read_grayscale(path)

    def test_grayscale_rgb_and_opaque_rgba_preserve_all_intensities(self):
        pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        bgr = np.repeat(pixels[:, :, None], 3, axis=2)
        bgra = np.dstack((bgr, np.full_like(pixels, 255)))
        for name, encoded in [("rgb.png", bgr), ("rgba.png", bgra)]:
            with self.subTest(name=name):
                path = self.write_png(name, encoded)
                with self.assertLogs("src.baseline.baseline", level="INFO"):
                    decoded = read_grayscale(path)
                np.testing.assert_array_equal(decoded, pixels)
                np.testing.assert_array_equal(
                    apply_viridis(decoded), apply_viridis(pixels)
                )

    def test_color_rgba_and_partially_transparent_grayscale_are_rejected(self):
        color = np.full((3, 4, 4), [0, 1, 0, 255], dtype=np.uint8)
        transparent = np.full((3, 4, 4), [80, 80, 80, 255], dtype=np.uint8)
        transparent[0, 0, 3] = 254
        for name, pixels, message in [
            ("color-rgba.png", color, "identical RGB"),
            ("transparent.png", transparent, "transparency"),
        ]:
            with self.subTest(name=name):
                path = self.write_png(name, pixels)
                with self.assertRaisesRegex(ValueError, message):
                    read_grayscale(path)

    def test_corrupt_and_empty_files_are_rejected(self):
        for contents in [b"not an image", b""]:
            path = self.input / "broken.png"
            path.write_bytes(contents)
            with self.assertRaises(ValueError):
                read_grayscale(path)
        with self.assertRaises(FileNotFoundError):
            read_grayscale(self.input / "missing.png")

    def test_batch_is_sorted_recursive_and_generates_manifest_and_gallery(self):
        pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
        self.write_png("b.png", pixels)
        self.write_png("nested/a.PNG", pixels)
        (self.input / "raw.txt").write_text("", encoding="utf-8")
        manifest_path = run_baseline(self.input, self.output, gallery_size=1)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["image_count"], 2)
        self.assertEqual(manifest["normalization"], "none")
        self.assertEqual(manifest["opencv_version"], cv2.__version__)
        self.assertEqual(
            [record["source"] for record in manifest["images"]],
            ["b.png", "nested/a.PNG"],
        )
        for record in manifest["images"]:
            output = self.output / record["output"]
            decoded = cv2.imdecode(
                np.frombuffer(output.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            np.testing.assert_array_equal(decoded[:, :, ::-1], apply_viridis(pixels))
            self.assertEqual((record["height"], record["width"]), pixels.shape)
        comparison = self.output / manifest["images"][0]["comparison"]
        gallery = cv2.imdecode(
            np.frombuffer(comparison.read_bytes(), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )[:, :, ::-1]
        np.testing.assert_array_equal(
            gallery[40:44, :6], cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
        )
        np.testing.assert_array_equal(gallery[40:44, 256:262], apply_viridis(pixels))
        ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
        np.testing.assert_array_equal(gallery[54:55, 256:512], apply_viridis(ramp))
        self.assertIsNone(manifest["images"][1]["comparison"])

    def test_gallery_can_be_disabled(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        run_baseline(self.input, self.output, gallery_size=0)
        self.assertFalse((self.output / "comparisons").exists())

    def test_existing_outputs_are_not_overwritten(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        run_baseline(self.input, self.output)
        original = (self.output / "manifest.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "empty or new"):
            run_baseline(self.input, self.output)
        self.assertEqual((self.output / "manifest.json").read_bytes(), original)

    def test_invalid_batch_paths_and_options(self):
        with self.assertRaises(FileNotFoundError):
            run_baseline(self.root / "absent", self.output)
        with self.assertRaisesRegex(ValueError, "No PNG"):
            run_baseline(self.input, self.output)
        for output in [self.input, self.input / "output", self.root]:
            with self.subTest(output=output):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    run_baseline(self.input, output)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            run_baseline(self.input, self.output, gallery_size=-1)

    def test_failed_run_has_no_completion_manifest(self):
        (self.input / "broken.png").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            run_baseline(self.input, self.output)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_encoding_and_write_errors_are_reported(self):
        rgb = apply_viridis(np.zeros((2, 3), dtype=np.uint8))
        with patch("src.baseline.baseline.cv2.imencode", return_value=(False, None)):
            with self.assertRaisesRegex(OSError, "encode"):
                save_rgb(self.root / "output.png", rgb)
        with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                save_rgb(self.root / "output.png", rgb)

    def test_cli_failure_is_logged_and_returns_nonzero(self):
        with self.assertLogs("src.baseline.baseline", level="ERROR") as logs:
            status = main(
                ["--input-dir", str(self.input), "--output-dir", str(self.output)]
            )
        self.assertEqual(status, 1)
        self.assertIn("No PNG", logs.output[0])

    def test_cli_success(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        status = main(
            [
                "--input-dir", str(self.input),
                "--output-dir", str(self.output),
                "--gallery-size", "0",
            ]
        )
        self.assertEqual(status, 0)
        self.assertTrue((self.output / "manifest.json").is_file())

    def test_command_line_processes_ten_images(self):
        project = Path(__file__).resolve().parents[1]
        for index in range(10):
            self.write_png(
                f"images/{index:08d}_000.png",
                np.full((16, 24), index * 25, dtype=np.uint8),
            )
        result = subprocess.run(
            [
                sys.executable,
                str(project / "src" / "baseline" / "baseline.py"),
                "--input-dir", str(self.input),
                "--output-dir", str(self.output),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads(
            (self.output / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["image_count"], 10)
        self.assertEqual(manifest["gallery_size"], 10)
        self.assertEqual(len(list((self.output / "images").rglob("*.png"))), 10)
        self.assertEqual(len(list((self.output / "comparisons").rglob("*.png"))), 10)


if __name__ == "__main__":
    unittest.main()
