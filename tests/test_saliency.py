import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.application import RunRequest, run_application
from src.baseline.baseline import apply_viridis
from src.main import main
from src.method_registry import MethodOptions
from src.saliency.mapping import jet_overlay, saliency_pseudocolor, saliency_weight

HAS_TORCH = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "PIL")
)


class SaliencyMappingTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20

    def test_weight_is_zero_up_to_threshold_and_one_at_full_saliency(self):
        weight = saliency_weight(np.array([0.0, 0.15, 0.575, 1.0], dtype=np.float32))
        np.testing.assert_allclose(weight, [0.0, 0.0, 0.5, 1.0], atol=1e-6)

    def test_pseudocolor_is_gray_without_saliency_and_viridis_at_full_saliency(self):
        low = np.full(self.gray.shape, 0.1, dtype=np.float32)
        full = np.ones(self.gray.shape, dtype=np.float32)
        np.testing.assert_array_equal(
            saliency_pseudocolor(self.gray, low), np.repeat(self.gray[:, :, None], 3, axis=2)
        )
        np.testing.assert_array_equal(
            saliency_pseudocolor(self.gray, full), apply_viridis(self.gray)
        )

    def test_jet_overlay_keeps_low_saliency_gray_and_colors_salient_pixels(self):
        saliency = np.zeros(self.gray.shape, dtype=np.float32)
        saliency[0, 0] = 1.0
        overlay = jet_overlay(self.gray, saliency)
        np.testing.assert_array_equal(overlay[1:], np.repeat(self.gray[1:, :, None], 3, axis=2))
        self.assertGreater(int(overlay[0, 0, 0]), int(overlay[0, 0, 2]))

    def test_mapping_rejects_mismatched_or_non_finite_saliency(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            saliency_pseudocolor(self.gray, np.zeros((2, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            jet_overlay(self.gray, np.full(self.gray.shape, np.nan, dtype=np.float32))


class SaliencyApplicationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "images"
        self.output = self.root / "run"
        self.input.mkdir()
        success, encoded = cv2.imencode(".png", np.arange(40 * 48, dtype=np.uint16).reshape(40, 48).astype(np.uint8))
        self.assertTrue(success)
        (self.input / "a.png").write_bytes(encoded.tobytes())

    def test_missing_checkpoint_fails_before_creating_output(self):
        arguments = [
            "run", "--input", str(self.input), "--output-dir", str(self.output),
            "--method", "viridis", "--method", "saliency",
            "--checkpoint", str(self.root / "missing.pth"),
        ]
        with self.assertLogs("content_aware_pseudocolor", level="ERROR") as logs:
            self.assertEqual(main(arguments), 1)
        self.assertIn("saliency:", logs.output[0])
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(HAS_TORCH, "torch, torchvision and pillow are required")
    def test_checkpoint_run_writes_both_saliency_images_and_manifest(self):
        import torch

        from src.saliency.core import DISEASE_CLASSES, GradCAM, build_model

        torch.manual_seed(0)
        checkpoint = self.root / "model.pth"
        torch.save(
            {
                "epoch": 3,
                "model_state_dict": build_model(pretrained=False).state_dict(),
                "disease_classes": DISEASE_CLASSES,
            },
            checkpoint,
        )
        with patch("src.saliency.runner.GradCAM", wraps=GradCAM) as gradcam:
            summary = run_application(RunRequest(
                self.input, self.output, methods=("saliency",), gallery_size=1,
                workers=2, options=MethodOptions(saliency_checkpoint=checkpoint),
            ))
        gradcam.assert_called_once()
        model, target_layer = gradcam.call_args.args
        self.assertTrue(target_layer is model.layer3[-1], "Grad-CAM must hook layer3[-1]")

        manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
        settings = manifest["methods"]["saliency"]
        self.assertEqual(settings["target_layer"], "layer3[-1]")
        self.assertEqual(settings["class_selection"], "top_predicted")
        self.assertEqual(settings["checkpoint_epoch"], 3)
        record = manifest["images"][0]["methods"]["saliency"]
        self.assertEqual(record["image"], "saliency/images/a.png")
        self.assertEqual(record["extra_images"], {"jet_overlay": "saliency/jet_overlay/a.png"})
        self.assertEqual(record["comparison"], "saliency/comparisons/a.png")
        details = record["details"]
        self.assertEqual(
            details["target_index"],
            int(np.argmax([details["probabilities"][name] for name in DISEASE_CLASSES])),
        )
        self.assertEqual(details["target_class"], DISEASE_CLASSES[details["target_index"]])
        with np.load(self.output / record["arrays"], allow_pickle=False) as archive:
            saliency = archive["saliency"]
        self.assertEqual((saliency.dtype, saliency.shape), (np.float32, (40, 48)))
        self.assertGreaterEqual(float(saliency.min()), 0.0)
        self.assertLessEqual(float(saliency.max()), 1.0)
        for path in ("saliency/images/a.png", "saliency/jet_overlay/a.png", "saliency/comparisons/a.png"):
            self.assertTrue((self.output / path).is_file(), path)


@unittest.skipUnless(HAS_TORCH, "torch, torchvision and pillow are required")
class GradCAMTests(unittest.TestCase):
    def test_top_class_map_matches_manual_grad_cam(self):
        import torch
        import torch.nn.functional as F

        from src.saliency.core import GradCAM

        torch.manual_seed(0)
        features = torch.nn.Conv2d(3, 4, 3, padding=1)
        model = torch.nn.Sequential(
            features, torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(), torch.nn.Linear(4, 3),
        ).eval()
        model.requires_grad_(False)
        image = torch.randn(1, 3, 8, 8)
        gradcam = GradCAM(model, features)
        try:
            cam, logits = gradcam.generate(image, output_size=(16, 12))
        finally:
            gradcam.remove_hooks()

        target = int(torch.argmax(logits[0]))
        activations = features(image)
        weights = model[4].weight[target].view(1, 4, 1, 1) / 64
        relu_mask = (activations > 0).float()
        gradients = weights * relu_mask
        expected = F.relu((gradients.mean(dim=(2, 3), keepdim=True) * activations).sum(1, keepdim=True))
        expected = F.interpolate(expected, size=(16, 12), mode="bilinear", align_corners=False)[0, 0]
        expected = (expected - expected.min()) / (expected.max() - expected.min())
        self.assertEqual(cam.shape, (16, 12))
        np.testing.assert_allclose(cam, expected.numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
