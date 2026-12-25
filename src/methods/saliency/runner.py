"""Grad-CAM saliency method for the application (requires torch and torchvision)."""

from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image

from .core import DISEASE_CLASSES, INPUT_SIZE, GradCAM, get_transforms, load_checkpoint_model
from .mapping import (
    ACTIVATION_THRESHOLD,
    OVERLAY_ALPHA,
    jet_overlay,
    render_saliency_comparison,
    saliency_pseudocolor,
)

if __package__ and "." in __package__:
    from ...method_registry import MethodOutput
else:
    from method_registry import MethodOutput


TARGET_LAYER = "layer3[-1]"
JET_OVERLAY = "jet_overlay"


class SaliencyRunner:
    """Explain the top-predicted class with Grad-CAM and color the image by saliency.

    Grad-CAM keeps per-call hook state, so only that step is serialized; the
    coloring of different images runs in parallel.
    """

    method_id = "saliency"
    parallel_safe = True

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        device: torch.device,
        model_settings: dict[str, Any],
    ) -> None:
        self._device = device
        self._transform = get_transforms()
        self._model_settings = model_settings
        self._gradcam = GradCAM(model, target_layer)
        self._gradcam_lock = Lock()

    def settings(self) -> dict[str, Any]:
        return {
            **self._model_settings,
            "classes": list(DISEASE_CLASSES),
            "class_selection": "top_predicted",
            "device": str(self._device),
            "model_input": (
                f"PIL bilinear resize to {INPUT_SIZE}x{INPUT_SIZE}, grayscale "
                "replicated to 3 channels, ImageNet mean/std normalization"
            ),
            "saliency": (
                "Grad-CAM (ReLU of gradient-weighted activations), bilinear "
                "upsampling to native size, min-max normalized to [0, 1]"
            ),
            "activation_threshold": ACTIVATION_THRESHOLD,
            "pseudocolor": (
                "gray + w * (Viridis(gray) - gray), "
                "w = clip((saliency - threshold) / (1 - threshold), 0, 1)"
            ),
            "jet_overlay": (
                f"OpenCV COLORMAP_JET of saliency over gray with alpha {OVERLAY_ALPHA} * w"
            ),
            "library_versions": {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
            },
        }

    def preprocess(self, original: np.ndarray) -> torch.Tensor:
        tensor = self._transform(Image.fromarray(original))
        return tensor.unsqueeze(0).to(self._device)

    def colorize(self, prepared: torch.Tensor, original: np.ndarray) -> MethodOutput:
        with self._gradcam_lock:
            saliency, logits = self._gradcam.generate(prepared, output_size=original.shape)
        saliency = saliency.astype(np.float32, copy=False)
        index = int(torch.argmax(logits[0]).item())
        probabilities = torch.sigmoid(logits[0]).cpu().tolist()
        return MethodOutput(
            rgb=saliency_pseudocolor(original, saliency),
            images={JET_OVERLAY: jet_overlay(original, saliency)},
            arrays={"saliency": saliency},
            details={
                "target_class": DISEASE_CLASSES[index],
                "target_index": index,
                "target_probability": probabilities[index],
                "probabilities": dict(zip(DISEASE_CLASSES, probabilities)),
            },
        )

    def render_comparison(self, original: np.ndarray, output: MethodOutput) -> np.ndarray:
        caption = (
            f"Top prediction: {output.details['target_class']} "
            f"({output.details['target_probability']:.3f})"
        )
        return render_saliency_comparison(
            original, output.images[JET_OVERLAY], output.rgb, caption
        )

    def close(self) -> None:
        self._gradcam.remove_hooks()


def create_saliency_runner(checkpoint: Path) -> SaliencyRunner:
    """Load the classifier and attach Grad-CAM to the last block of ResNet50 layer3."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(checkpoint).expanduser().resolve()
    model, saved = load_checkpoint_model(checkpoint, device)
    # Grad-CAM needs activation gradients only; skip weight gradients.
    model.requires_grad_(False)
    epoch = saved.get("epoch")
    return SaliencyRunner(
        model,
        model.layer3[-1],
        device,
        {
            "checkpoint": str(checkpoint),
            "checkpoint_epoch": epoch if isinstance(epoch, int) else None,
            "model": "ResNet50 multi-label classifier (sigmoid outputs)",
            "target_layer": TARGET_LAYER,
        },
    )
