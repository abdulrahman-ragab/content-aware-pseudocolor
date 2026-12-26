import dataclasses
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.application import METHODS, RunRequest, run_application, save_arrays, save_rgb
from src.baseline.baseline import apply_viridis, render_comparison
from src.main import main
from src.method_registry import MethodOutput, MethodSpec, ViridisRunner


def decode_rgb(path: Path) -> np.ndarray:
    decoded = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    return decoded[:, :, ::-1]


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "images"
        self.output = self.root / "run"
        self.input.mkdir()

    def write_png(self, relative, pixels):
        path = self.input / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(".png", pixels)
        self.assertTrue(success)
        path.write_bytes(encoded.tobytes())
        return path

    def test_folder_run_matches_viridis_and_records_manifest(self):
        first = np.arange(24, dtype=np.uint8).reshape(4, 6)
        second = np.full((3, 5), 200, dtype=np.uint8)
        self.write_png("b.png", first)
        self.write_png("nested/a.PNG", second)
        summary = run_application(RunRequest(self.input, self.output, gallery_size=1))

        self.assertEqual(summary.image_count, 2)
        manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 3)
        self.assertEqual(manifest["image_count"], 2)
        self.assertEqual(list(manifest["methods"]), ["viridis"])
        self.assertIn("python", manifest["library_versions"])
        self.assertEqual(manifest["gallery_size"], 1)
        self.assertEqual(
            [record["source"] for record in manifest["images"]], ["b.png", "nested/a.PNG"]
        )
        for record, pixels in zip(manifest["images"], [first, second]):
            self.assertEqual((record["height"], record["width"]), pixels.shape)
            method_record = record["methods"]["viridis"]
            output = self.output / method_record["image"]
            np.testing.assert_array_equal(decode_rgb(output), apply_viridis(pixels))
        self.assertEqual(
            manifest["images"][0]["methods"]["viridis"]["comparison"],
            "viridis/comparisons/b.png",
        )
        np.testing.assert_array_equal(
            decode_rgb(self.output / "viridis" / "comparisons" / "b.png"),
            render_comparison(first, apply_viridis(first)),
        )
        self.assertIsNone(manifest["images"][1]["methods"]["viridis"]["comparison"])
        self.assertEqual(
            sorted(p.name for p in self.output.iterdir()), ["manifest.json", "viridis"]
        )

    def test_single_image_input_uses_its_file_name(self):
        image = self.write_png("nested/one.png", np.zeros((2, 3), dtype=np.uint8))
        summary = run_application(RunRequest(image, self.output, gallery_size=0))
        manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["images"][0]["methods"]["viridis"]["image"],
            "viridis/images/one.png",
        )
        self.assertFalse((self.output / "viridis" / "comparisons").exists())

    def test_method_preprocessing_runs_before_coloring_without_changing_shared_input(self):
        pixels = np.arange(6, dtype=np.uint8).reshape(2, 3)
        self.write_png("a.png", pixels)
        calls = []

        class TrackingRunner(ViridisRunner):
            def preprocess(self, original):
                calls.append(original.copy())
                return super().preprocess(original)

        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: TrackingRunner())
        with patch.dict(METHODS, {"viridis": spec}):
            run_application(RunRequest(self.input, self.output, gallery_size=0))
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0], pixels)

    def test_parallel_run_matches_single_worker_and_keeps_sorted_order(self):
        images = {f"{index:02d}.png": np.full((5, 7), index * 9, dtype=np.uint8) for index in range(12)}
        for name, pixels in images.items():
            self.write_png(name, pixels)
        manifests = []
        for workers in (1, 4):
            output = self.root / f"workers-{workers}"
            summary = run_application(
                RunRequest(self.input, output, gallery_size=3, workers=workers)
            )
            manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["workers"], workers)
            manifests.append(manifest["images"])
            for name, pixels in images.items():
                np.testing.assert_array_equal(
                    decode_rgb(output / "viridis" / "images" / name), apply_viridis(pixels)
                )
        self.assertEqual(manifests[0], manifests[1])
        self.assertEqual([record["source"] for record in manifests[1]], sorted(images))

    def test_methods_not_parallel_safe_run_on_one_thread(self):
        for index in range(4):
            self.write_png(f"{index}.png", np.zeros((2, 3), dtype=np.uint8))
        class LockedRunner(ViridisRunner):
            parallel_safe = False

            def __init__(self):
                self.active = 0
                self.max_active = 0

            def colorize(self, prepared, original):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                time.sleep(0.02)
                try:
                    return super().colorize(prepared, original)
                finally:
                    self.active -= 1

        runner = LockedRunner()
        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: runner)
        with patch.dict(METHODS, {"viridis": spec}):
            summary = run_application(RunRequest(self.input, self.output, workers=4))
        manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["workers"], 4)
        self.assertEqual(runner.max_active, 1)

    def test_invalid_requests_fail_before_creating_output(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        cases = [
            (RunRequest(self.input, self.output, methods=("content-aware",)), "Unavailable"),
            (RunRequest(self.input, self.output, methods=()), "at least one"),
            (RunRequest(self.input, self.output, gallery_size=-1), "non-negative"),
            (RunRequest(self.input, self.output, workers=0), "Workers"),
            (RunRequest(self.input, self.input / "out"), "overlap"),
            (RunRequest(self.input, self.root), "overlap"),
        ]
        for request, message in cases:
            with self.subTest(message=message, output=request.output_dir):
                with self.assertRaisesRegex(ValueError, message):
                    run_application(request)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.input / "out").exists())

    def test_unavailable_methods_report_all_reasons_before_output(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        specs = {
            "first": MethodSpec("first", lambda _: "missing checkpoint", METHODS["viridis"].create),
            "second": MethodSpec("second", lambda _: "missing torch", METHODS["viridis"].create),
        }
        with patch.dict(METHODS, specs, clear=True):
            with self.assertRaisesRegex(ValueError, "first: missing checkpoint; second: missing torch"):
                run_application(RunRequest(self.input, self.output, methods=("first", "second")))
        self.assertFalse(self.output.exists())

    def test_create_failure_does_not_create_output(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))

        def fail_create(options):
            raise RuntimeError("model initialization failed")

        spec = MethodSpec("broken", lambda _: None, fail_create)
        with patch.dict(METHODS, {"broken": spec}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "initialization"):
                run_application(RunRequest(self.input, self.output, methods=("broken",)))
        self.assertFalse(self.output.exists())

    def test_runner_is_closed_on_success_and_processing_failure(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        closed = []

        class ClosingRunner(ViridisRunner):
            def close(self):
                closed.append(True)

        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: ClosingRunner())
        with patch.dict(METHODS, {"viridis": spec}):
            run_application(RunRequest(self.input, self.output, gallery_size=0))
        self.assertEqual(closed, [True])

        closed.clear()
        (self.input / "bad.png").write_bytes(b"not png")
        with patch.dict(METHODS, {"viridis": spec}):
            with self.assertRaises(ValueError):
                run_application(
                    RunRequest(self.input, self.root / "failed", gallery_size=0)
                )
        self.assertEqual(closed, [True])

    def test_close_failure_prevents_completed_manifest(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))

        class CloseFailRunner(ViridisRunner):
            def close(self):
                raise RuntimeError("model cleanup failed")

        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: CloseFailRunner())
        with patch.dict(METHODS, {"viridis": spec}):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                run_application(RunRequest(self.input, self.output, gallery_size=0))
        self.assertFalse((self.output / "manifest.json").exists())

    def test_arrays_and_details_are_saved_and_recorded(self):
        self.write_png("nested/a.png", np.arange(6, dtype=np.uint8).reshape(2, 3))
        expected = np.arange(6, dtype=np.float32).reshape(2, 3)

        class ArrayRunner(ViridisRunner):
            def colorize(self, prepared, original):
                return MethodOutput(
                    rgb=apply_viridis(original),
                    arrays={"saliency": expected},
                    details={"class": "Pneumonia", "probability": 0.75},
                )

        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: ArrayRunner())
        with patch.dict(METHODS, {"viridis": spec}):
            summary = run_application(RunRequest(self.input, self.output, gallery_size=0))
        record = json.loads(summary.manifest_path.read_text(encoding="utf-8"))["images"][0]
        method_record = record["methods"]["viridis"]
        self.assertEqual(method_record["arrays"], "viridis/arrays/nested/a.png.npz")
        self.assertEqual(
            method_record["details"],
            {"class": "Pneumonia", "probability": 0.75},
        )
        with np.load(self.output / method_record["arrays"], allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["saliency"], expected)

    def test_extra_images_are_saved_and_invalid_names_fail(self):
        pixels = np.arange(6, dtype=np.uint8).reshape(2, 3)
        self.write_png("nested/a.png", pixels)
        extra = np.full((2, 3, 3), 7, dtype=np.uint8)

        def runner_with(images):
            class ExtraRunner(ViridisRunner):
                def colorize(self, prepared, original):
                    return MethodOutput(rgb=apply_viridis(original), images=images)
            return dataclasses.replace(METHODS["viridis"], create=lambda _: ExtraRunner())

        with patch.dict(METHODS, {"viridis": runner_with({"jet_overlay": extra})}):
            summary = run_application(RunRequest(self.input, self.output, gallery_size=0))
        record = json.loads(summary.manifest_path.read_text(encoding="utf-8"))["images"][0]
        self.assertEqual(
            record["methods"]["viridis"]["extra_images"],
            {"jet_overlay": "viridis/jet_overlay/nested/a.png"},
        )
        np.testing.assert_array_equal(
            decode_rgb(self.output / "viridis" / "jet_overlay" / "nested" / "a.png"), extra
        )

        for images, message in [
            ({"comparisons": extra}, "Reserved"),
            ({"../x": extra}, "Invalid output name"),
            ({"small": extra[:1]}, "expected uint8"),
        ]:
            with self.subTest(message=message):
                output = self.root / message.replace(" ", "_")
                with patch.dict(METHODS, {"viridis": runner_with(images)}):
                    with self.assertRaisesRegex(ValueError, message):
                        run_application(RunRequest(self.input, output, gallery_size=0))
                self.assertFalse((output / "manifest.json").exists())

    def test_non_json_details_fail_without_publishing_manifest(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))

        class InvalidDetailsRunner(ViridisRunner):
            def colorize(self, prepared, original):
                return MethodOutput(
                    rgb=apply_viridis(original),
                    details={"probability": float("nan")},
                )

        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: InvalidDetailsRunner())
        with patch.dict(METHODS, {"viridis": spec}):
            with self.assertRaisesRegex(ValueError, "finite JSON-compatible"):
                run_application(RunRequest(self.input, self.output, gallery_size=0))
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertEqual(
            list(self.output.glob(".manifest-*.tmp")),
            [],
        )

    def test_runtime_error_returns_cli_failure(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))

        class FailingRunner(ViridisRunner):
            def colorize(self, prepared, original):
                raise RuntimeError("device failure")

        spec = dataclasses.replace(METHODS["viridis"], create=lambda _: FailingRunner())
        arguments = [
            "run", "--input", str(self.input), "--output-dir", str(self.output),
            "--method", "viridis",
        ]
        with patch.dict(METHODS, {"viridis": spec}):
            with self.assertLogs("content_aware_pseudocolor", level="ERROR") as logs:
                self.assertEqual(main(arguments), 1)
        self.assertIn("device failure", logs.output[0])

    def test_cli_accepts_repeated_methods_and_deduplicates(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        arguments = [
            "run", "--input", str(self.input), "--output-dir", str(self.output),
            "--method", "viridis", "--method", "viridis",
        ]
        self.assertEqual(main(arguments), 0)
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(list(manifest["methods"]), ["viridis"])

    def test_save_arrays_round_trip_and_rejects_object_arrays(self):
        path = self.root / "array.npz"
        value = np.arange(4, dtype=np.float32)
        save_arrays(path, {"saliency": value})
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["saliency"], value)
        with self.assertRaisesRegex(ValueError, "Object arrays"):
            save_arrays(path, {"unsafe": np.array([object()], dtype=object)})

    def test_existing_output_is_not_overwritten(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        self.output.mkdir()
        (self.output / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "empty or new"):
            run_application(RunRequest(self.input, self.output))
        self.assertEqual(sorted(p.name for p in self.output.iterdir()), ["keep.txt"])

    def test_failed_run_publishes_no_manifest(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        (self.input / "b.png").write_bytes(b"corrupt")
        for workers in (1, 4):
            output = self.root / f"failed-{workers}"
            with self.subTest(workers=workers):
                with self.assertRaises(ValueError):
                    run_application(RunRequest(self.input, output, workers=workers))
                self.assertFalse((output / "manifest.json").exists())
        self.assertTrue((self.root / "failed-1" / "viridis" / "images" / "a.png").is_file())

    def test_save_rgb_round_trip_and_errors(self):
        rgb = apply_viridis(np.array([[0, 255]], dtype=np.uint8))
        path = self.root / "nested" / "saved.png"
        save_rgb(path, rgb)
        np.testing.assert_array_equal(decode_rgb(path), rgb)
        with patch("src.application.cv2.imencode", return_value=(False, None)):
            with self.assertRaisesRegex(OSError, "encode"):
                save_rgb(self.root / "output.png", rgb)
        with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                save_rgb(self.root / "output.png", rgb)

    def test_cli_run_success_and_failure(self):
        self.write_png("a.png", np.zeros((2, 3), dtype=np.uint8))
        arguments = ["run", "--input", str(self.input), "--output-dir", str(self.output)]
        self.assertEqual(main(arguments), 0)
        self.assertTrue((self.output / "manifest.json").is_file())
        with self.assertLogs("content_aware_pseudocolor", level="ERROR") as logs:
            self.assertEqual(main(arguments), 1)
        self.assertIn("empty or new", logs.output[0])

    def test_run_works_when_only_src_is_shipped(self):
        project = Path(__file__).resolve().parents[1]
        shipped = self.root / "app"
        shutil.copytree(
            project / "src", shipped / "src", ignore=shutil.ignore_patterns("__pycache__")
        )
        pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.write_png("a.png", pixels)
        environment = {**os.environ, "PYTHONPATH": ""}
        for command, name in [
            ([str(shipped / "src" / "main.py")], "script"),
            (["-m", "src.main"], "module"),
        ]:
            with self.subTest(name=name):
                output = self.root / name
                result = subprocess.run(
                    [
                        sys.executable, *command, "run", "--input", str(self.input),
                        "--output-dir", str(output), "--method", "viridis",
                    ],
                    cwd=shipped, env=environment, capture_output=True, text=True,
                    check=False, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                np.testing.assert_array_equal(
                    decode_rgb(output / "viridis" / "images" / "a.png"),
                    apply_viridis(pixels),
                )
                self.assertTrue((output / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
