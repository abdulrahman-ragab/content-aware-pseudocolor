
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image

from dataset import (
    NIHChestXrayDataset,
    DISEASE_CLASSES,
    IMAGE_DIR,
    SPLIT_DIR,
)

from cnn_model import (
    build_model,
    DEVICE,
    BEST_MODEL_PATH,
)


# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = Path(__file__).resolve().parent / "results"
GRADCAM_DIR = RESULTS_DIR / "gradcam"

CHECKPOINT_PATH = BEST_MODEL_PATH
TEST_CSV = SPLIT_DIR / "test.csv"

# Select test image by row index.
SAMPLE_INDEX = 0

# Overlay configuration.
OVERLAY_ALPHA = 0.65
ACTIVATION_THRESHOLD = 0.15

# Heatmap colormap.
HEATMAP_CMAP = "jet"


# ============================================================
# Grad-CAM Implementation
# ============================================================

class GradCAM:
    """
    Grad-CAM implementation for a classification model.

    Extracts feature maps and gradients from a target layer
    to generate class-specific activation maps.
    """

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self._forward_hook
        )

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

    def generate(self, input_tensor, class_index):
        """
        Generate a class-specific Grad-CAM map.

        Args:
            input_tensor: Image tensor [1, 3, H, W].
            class_index: Target disease class index.

        Returns:
            Normalized saliency map and model logits.
        """

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        with torch.enable_grad():

            # Forward pass.
            logits = self.model(input_tensor)

            # Select target class score.
            target_score = logits[:, class_index].sum()

            # Backpropagate to calculate feature-map gradients.
            target_score.backward()

        if self.activations is None:
            raise RuntimeError(
                "Failed to capture feature maps."
            )

        if self.gradients is None:
            raise RuntimeError(
                "Failed to capture gradients."
            )

        activations = self.activations.detach()
        gradients = self.gradients.detach()

        # Global average pooling of gradients.
        weights = torch.mean(
            gradients,
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps.
        cam = torch.sum(
            weights * activations,
            dim=1,
            keepdim=True
        )

        # Keep positive contributions.
        cam = F.relu(cam)

        # Resize to model input dimensions.
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze(0).squeeze(0)

        cam = self.normalize(cam)

        return cam.cpu().numpy(), logits.detach()

    def remove_hooks(self):
        self.hook.remove()


# ============================================================
# Model Loading
# ============================================================

def load_trained_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Please train the CNN model first."
        )

    print("Loading trained ResNet50...")

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print(
        "Loaded checkpoint from epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    return model


# ============================================================
# Dataset Loading
# ============================================================

def load_test_dataset():

    if not TEST_CSV.exists():
        raise FileNotFoundError(
            f"Test split not found: {TEST_CSV}"
        )

    return NIHChestXrayDataset(
        csv_file=TEST_CSV
    )


# ============================================================
# Image Loading
# ============================================================

def load_original_image(image_name):

    image_path = Path(IMAGE_DIR) / image_name

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        original_image = image.convert("L").copy()

    return np.array(original_image)


def prepare_input(dataset, index):

    if index < 0 or index >= len(dataset):
        raise IndexError(
            f"Sample index {index} is out of range. "
            f"Dataset size: {len(dataset)}"
        )

    image_tensor, target = dataset[index]

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    row = dataset.metadata.iloc[index]

    image_name = row["Image Index"]

    original_image = load_original_image(image_name)

    return (
        image_tensor,
        target,
        row,
        image_name,
        original_image,
    )


# ============================================================
# Prediction and Ground-Truth Class Selection
# ============================================================

def get_prediction_info(logits):

    probabilities = torch.sigmoid(logits)[0]

    predicted_index = torch.argmax(probabilities).item()

    predicted_class = DISEASE_CLASSES[predicted_index]

    predicted_probability = probabilities[
        predicted_index
    ].item()

    return (
        predicted_index,
        predicted_class,
        predicted_probability,
        probabilities.detach().cpu().numpy(),
    )


def get_ground_truth_classes(target):

    target = target.detach().cpu().numpy()

    ground_truth_indices = np.where(target == 1)[0]

    ground_truth_classes = [
        DISEASE_CLASSES[index]
        for index in ground_truth_indices
    ]

    return ground_truth_classes


# ============================================================
# Resize Saliency Map
# ============================================================

def resize_saliency_map(saliency_map, original_shape):

    height, width = original_shape

    saliency_tensor = torch.from_numpy(
        saliency_map
    ).float().unsqueeze(0).unsqueeze(0)

    resized = F.interpolate(
        saliency_tensor,
        size=(height, width),
        mode="bilinear",
        align_corners=False
    )

    return resized.squeeze().numpy()


# ============================================================
# Save Grad-CAM Results
# ============================================================

def save_results(
    original_image,
    saliency_map,
    image_name,
    disease_name,
    probability,
    explanation_type,
):

    image_id = Path(image_name).stem

    output_dir = (
        GRADCAM_DIR
        / image_id
        / explanation_type
        / disease_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Resize heatmap to original X-ray dimensions.
    saliency_resized = resize_saliency_map(
        saliency_map,
        original_image.shape
    )

    saliency_resized = np.clip(
        saliency_resized,
        0.0,
        1.0
    )

    # --------------------------------------------------------
    # 1. Original grayscale image
    # --------------------------------------------------------

    plt.figure(figsize=(8, 8))

    plt.imshow(
        original_image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    plt.title("Original Chest X-ray")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        output_dir / "original.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 2. Grad-CAM heatmap
    # --------------------------------------------------------

    plt.figure(figsize=(8, 8))

    plt.imshow(
        saliency_resized,
        cmap=HEATMAP_CMAP,
        vmin=0,
        vmax=1
    )

    plt.title(
        f"Grad-CAM: {disease_name}"
    )

    plt.axis("off")

    plt.colorbar(
        fraction=0.046,
        pad=0.04,
        label="Normalized activation"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "gradcam_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 3. Improved Grad-CAM overlay
    # --------------------------------------------------------

    # Low activation areas become transparent.
    # High activation areas become more visible.
    alpha_mask = np.clip(
        (
            saliency_resized - ACTIVATION_THRESHOLD
        ) / (
            1.0 - ACTIVATION_THRESHOLD
        ),
        0.0,
        1.0
    ) * OVERLAY_ALPHA

    fig, ax = plt.subplots(figsize=(8, 8))

    # Display original X-ray.
    ax.imshow(
        original_image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    # Overlay class-specific heatmap.
    heatmap = ax.imshow(
        saliency_resized,
        cmap=HEATMAP_CMAP,
        alpha=alpha_mask,
        vmin=0,
        vmax=1
    )

    ax.set_title(
        f"{explanation_type.replace('_', ' ').title()}\n"
        f"{disease_name} | Probability: {probability:.3f}"
    )

    ax.axis("off")

    fig.colorbar(
        heatmap,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Normalized Grad-CAM activation"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "gradcam_overlay.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 4. Grayscale saliency map
    # --------------------------------------------------------

    saliency_uint8 = (
        saliency_resized * 255
    ).astype(np.uint8)

    Image.fromarray(
        saliency_uint8,
        mode="L"
    ).save(
        output_dir / "saliency_map.png"
    )

    # --------------------------------------------------------
    # 5. Numerical saliency map
    # --------------------------------------------------------

    np.save(
        output_dir / "saliency_map.npy",
        saliency_resized.astype(np.float32)
    )

    print(
        f"Saved {explanation_type} Grad-CAM for "
        f"{disease_name} to:"
    )

    print(output_dir)


# ============================================================
# Generate Grad-CAM for a Specific Class
# ============================================================

def generate_class_gradcam(
    gradcam,
    input_tensor,
    original_image,
    image_name,
    class_index,
    disease_name,
    probability,
    explanation_type,
):

    print(
        f"\nGenerating {explanation_type} Grad-CAM "
        f"for {disease_name}..."
    )

    saliency_map, _ = gradcam.generate(
        input_tensor,
        class_index
    )

    print("Saliency map shape:", saliency_map.shape)

    print(
        "Saliency range:",
        float(saliency_map.min()),
        "to",
        float(saliency_map.max())
    )

    save_results(
        original_image=original_image,
        saliency_map=saliency_map,
        image_name=image_name,
        disease_name=disease_name,
        probability=probability,
        explanation_type=explanation_type,
    )


# ============================================================
# Main Grad-CAM Pipeline
# ============================================================

def main():

    print("=" * 65)
    print("GRAD-CAM EXPLAINABILITY")
    print("=" * 65)

    print("Device:", DEVICE)

    # Load test dataset.
    dataset = load_test_dataset()

    print("Test dataset size:", len(dataset))

    # Load trained model.
    model = load_trained_model()

    # Prepare selected test image.
    (
        input_tensor,
        target,
        row,
        image_name,
        original_image,
    ) = prepare_input(
        dataset,
        SAMPLE_INDEX
    )

    print("\nSelected image:", image_name)

    print(
        "Ground-truth labels:",
        row["Finding Labels"]
    )

    # --------------------------------------------------------
    # Register Grad-CAM hook.
    # --------------------------------------------------------

    target_layer = model.layer4[-1]

    gradcam = GradCAM(
        model=model,
        target_layer=target_layer
    )

    try:

        # ----------------------------------------------------
        # Initial forward pass.
        # Required to select predicted disease.
        # ----------------------------------------------------

        with torch.enable_grad():
            initial_logits = model(input_tensor)

        (
            predicted_index,
            predicted_class,
            predicted_probability,
            all_probabilities,
        ) = get_prediction_info(initial_logits)

        print("\nPrediction-based explanation")
        print("-" * 40)

        print("Predicted class:", predicted_class)

        print(
            f"Predicted probability: "
            f"{predicted_probability:.4f}"
        )

        # ----------------------------------------------------
        # Ground-truth class selection.
        # ----------------------------------------------------

        ground_truth_classes = get_ground_truth_classes(
            target
        )

        print("\nGround-truth-based explanation")
        print("-" * 40)

        print(
            "Ground-truth classes:",
            ground_truth_classes
        )

        # ----------------------------------------------------
        # 1. Prediction-based Grad-CAM.
        # ----------------------------------------------------

        generate_class_gradcam(
            gradcam=gradcam,
            input_tensor=input_tensor,
            original_image=original_image,
            image_name=image_name,
            class_index=predicted_index,
            disease_name=predicted_class,
            probability=predicted_probability,
            explanation_type="prediction_based",
        )

        # ----------------------------------------------------
        # 2. Ground-truth-based Grad-CAM.
        # Generate one map for every positive disease label.
        # ----------------------------------------------------

        if not ground_truth_classes:

            print(
                "\nNo positive disease labels found. "
                "Skipping ground-truth Grad-CAM."
            )

        else:

            for disease_name in ground_truth_classes:

                class_index = DISEASE_CLASSES.index(
                    disease_name
                )

                probability = float(
                    all_probabilities[class_index]
                )

                generate_class_gradcam(
                    gradcam=gradcam,
                    input_tensor=input_tensor,
                    original_image=original_image,
                    image_name=image_name,
                    class_index=class_index,
                    disease_name=disease_name,
                    probability=probability,
                    explanation_type="ground_truth_based",
                )

    finally:

        gradcam.remove_hooks()

    print("\n" + "=" * 65)
    print("GRAD-CAM PIPELINE COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
