"""Side-effect-free classifier, input transform, and Grad-CAM.

Shared by the training/demo scripts in this folder and by the application's
saliency method, so the model input and explanation are computed one way.
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

if __package__:
    from .paths import DEFAULT_CHECKPOINT
else:
    from paths import DEFAULT_CHECKPOINT


DISEASE_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

NUM_CLASSES = len(DISEASE_CLASSES)

CLASS_TO_IDX = {disease: index for index, disease in enumerate(DISEASE_CLASSES)}

INPUT_SIZE = 224


def get_transforms():
    """Model input transform used for training, evaluation, and explanation."""
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def build_model(pretrained=True):
    """ResNet50 with a 14-class head returning raw logits."""
    model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def load_checkpoint_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    """Load trained weights into an evaluation-mode model on `device`."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception as error:
        raise RuntimeError(
            f"Could not load checkpoint {checkpoint_path}: {error}"
        ) from error
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
    classes = checkpoint.get("disease_classes")
    if classes is not None and list(classes) != DISEASE_CLASSES:
        raise RuntimeError(
            f"Checkpoint classes do not match the expected 14 classes: {checkpoint_path}"
        )
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


class GradCAM:
    """Class-specific Grad-CAM from one target layer's activations and gradients."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.hook = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        if not output.requires_grad:
            raise RuntimeError(
                "Feature maps do not require gradients. "
                "Use torch.enable_grad() during forward propagation."
            )
        output.register_hook(self._gradient_hook)

    def _gradient_hook(self, gradient):
        self.gradients = gradient

    @staticmethod
    def normalize(cam):
        cam_min = torch.min(cam)
        cam_max = torch.max(cam)
        denominator = cam_max - cam_min
        if denominator.item() < 1e-8:
            return torch.zeros_like(cam)
        return (cam - cam_min) / denominator

    def generate(self, input_tensor, class_index=None, output_size=None):
        """Return a [0, 1] saliency map and the logits for one [1, 3, H, W] input.

        `class_index=None` explains the top-scoring class from the same forward
        pass. `output_size` defaults to the input tensor's spatial size.
        """
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            # Input gradients let Grad-CAM work when model weights are frozen.
            input_tensor = input_tensor.detach().requires_grad_(True)
            logits = self.model(input_tensor)
            if class_index is None:
                class_index = int(torch.argmax(logits[0]).item())
            logits[:, class_index].sum().backward()

        if self.activations is None:
            raise RuntimeError("Failed to capture feature maps.")
        if self.gradients is None:
            raise RuntimeError("Failed to capture gradients.")

        activations = self.activations.detach()
        gradients = self.gradients.detach()
        self.activations = None
        self.gradients = None

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = F.relu(torch.sum(weights * activations, dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=tuple(output_size or input_tensor.shape[2:]),
            mode="bilinear",
            align_corners=False,
        )
        cam = self.normalize(cam.squeeze(0).squeeze(0))
        return cam.cpu().numpy(), logits.detach()

    def remove_hooks(self):
        self.hook.remove()
