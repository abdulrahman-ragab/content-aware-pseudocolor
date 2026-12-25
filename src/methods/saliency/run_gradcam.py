
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from dataset import DISEASE_CLASSES

from cnn_model import (
    DEVICE,
    BATCH_SIZE,
    NUM_WORKERS,
)

from gradcam import (
    GradCAM,
    load_trained_model,
    load_test_dataset,
    load_original_image,
)


# ============================================================
# Configuration
# ============================================================

NUMBER_OF_CASES = 20

MIN_CONFIDENCE = 0.50

OVERLAY_ALPHA = 0.65
ACTIVATION_THRESHOLD = 0.15

HEATMAP_CMAP = "jet"

OUTPUT_DIR = (
    Path(__file__).resolve().parents[2]
    / "results" / "saliency"
    / "test_cases"
)


# ============================================================
# Model Predictions
# ============================================================

@torch.no_grad()
def predict_batch(model, images):

    images = images.to(DEVICE)

    logits = model(images)

    probabilities = torch.sigmoid(logits)

    return probabilities.cpu().numpy()


# ============================================================
# Find Correctly Classified Cases
# ============================================================

def find_correct_cases(model, dataset):

    print("\nSearching for correctly classified images...")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    correct_cases = []

    offset = 0

    for batch_number, (images, targets) in enumerate(loader):

        probabilities = predict_batch(model, images)

        targets = targets.numpy()

        for local_index in range(len(images)):

            global_index = offset + local_index

            prediction = probabilities[local_index]

            ground_truth = targets[local_index]

            predicted_index = int(np.argmax(prediction))

            predicted_probability = float(
                prediction[predicted_index]
            )

            ground_truth_indices = np.where(
                ground_truth == 1
            )[0]

            # Skip images without disease annotations.
            if len(ground_truth_indices) == 0:
                continue

            # Check whether the top predicted class
            # exists in the ground-truth annotations.
            prediction_is_correct = (
                predicted_index in ground_truth_indices
            )

            confidence_is_sufficient = (
                predicted_probability >= MIN_CONFIDENCE
            )

            if prediction_is_correct and confidence_is_sufficient:

                correct_cases.append({

                    "index": global_index,

                    "image_name": dataset.metadata.iloc[
                        global_index
                    ]["Image Index"],

                    "ground_truth_indices": ground_truth_indices,

                    "ground_truth": [
                        DISEASE_CLASSES[i]
                        for i in ground_truth_indices
                    ],

                    "predicted_index": predicted_index,

                    "predicted_class": DISEASE_CLASSES[
                        predicted_index
                    ],

                    "predicted_probability": predicted_probability,

                })

        offset += len(images)

        if (batch_number + 1) % 10 == 0:

            print(
                f"Scanned {offset}/{len(dataset)} images. "
                f"Correct cases: {len(correct_cases)}"
            )

    print(
        f"\nTotal correctly classified candidates: "
        f"{len(correct_cases)}"
    )

    return correct_cases


# ============================================================
# Resize Saliency Map
# ============================================================

def resize_saliency_map(saliency_map, original_shape):

    tensor = torch.from_numpy(
        saliency_map
    ).float().unsqueeze(0).unsqueeze(0)

    resized = F.interpolate(
        tensor,
        size=original_shape,
        mode="bilinear",
        align_corners=False
    )

    return resized.squeeze().numpy()


# ============================================================
# Generate Overlay
# ============================================================

def create_overlay(original_image, saliency_map):

    resized_map = resize_saliency_map(
        saliency_map,
        original_image.shape
    )

    resized_map = np.clip(
        resized_map,
        0.0,
        1.0
    )

    alpha_mask = np.clip(
        (resized_map - ACTIVATION_THRESHOLD)
        / (1.0 - ACTIVATION_THRESHOLD),
        0.0,
        1.0
    ) * OVERLAY_ALPHA

    return resized_map, alpha_mask


# ============================================================
# Generate One Comparison Image
# ============================================================

def generate_comparison(
    gradcam,
    dataset,
    case,
    case_number,
):

    image_name = case["image_name"]

    image_index = case["index"]

    ground_truth_labels = case["ground_truth"]

    predicted_index = case["predicted_index"]

    predicted_class = case["predicted_class"]

    probability = case["predicted_probability"]

    print("\n" + "=" * 65)

    print(f"TEST CASE {case_number}/{NUMBER_OF_CASES}")

    print("=" * 65)

    print("Image:", image_name)

    print("Ground truth:", ", ".join(ground_truth_labels))

    print("Prediction:", predicted_class)

    print(f"Probability: {probability:.4f}")

    # --------------------------------------------------------
    # Load image.
    # --------------------------------------------------------

    image_tensor, target = dataset[image_index]

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    original_image = load_original_image(image_name)

    # --------------------------------------------------------
    # Generate predicted-class saliency.
    # --------------------------------------------------------

    print("Generating prediction saliency...")

    predicted_map, _ = gradcam.generate(
        image_tensor,
        predicted_index
    )

    # --------------------------------------------------------
    # Resize saliency map and generate alpha mask.
    # --------------------------------------------------------

    pred_map, pred_alpha = create_overlay(
        original_image,
        predicted_map
    )

    # --------------------------------------------------------
    # Create two-panel comparison.
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 7)
    )

    fig.suptitle(
        f"Test Case {case_number:02d} | {image_name}",
        fontsize=17,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Panel 1: Ground Truth Labels.
    # --------------------------------------------------------

    axes[0].imshow(
        original_image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0].set_title(
        "Ground Truth Labels",
        fontsize=13
    )

    label_text = "\n".join(
        f"• {label}"
        for label in ground_truth_labels
    )

    axes[0].text(
        0.04,
        0.96,
        label_text,
        transform=axes[0].transAxes,
        verticalalignment="top",
        fontsize=11,
        color="black",
        bbox=dict(
            facecolor="white",
            alpha=0.92,
            edgecolor="green",
            boxstyle="round,pad=0.6"
        )
    )

    axes[0].axis("off")

    # --------------------------------------------------------
    # Panel 2: Prediction Saliency.
    # --------------------------------------------------------

    axes[1].imshow(
        original_image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1].imshow(
        pred_map,
        cmap=HEATMAP_CMAP,
        alpha=pred_alpha,
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        f"Prediction Saliency\n"
        f"{predicted_class} ({probability:.3f})",
        fontsize=13
    )

    axes[1].axis("off")

    # --------------------------------------------------------
    # Save comparison image.
    # --------------------------------------------------------

    plt.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    output_path = (
        OUTPUT_DIR
        / f"comparison_{case_number:02d}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Save numerical prediction saliency map.
    # --------------------------------------------------------

    np.savez_compressed(
        OUTPUT_DIR / f"saliency_{case_number:02d}.npz",

        prediction=pred_map.astype(np.float32),

    )

    print("Saved:", output_path)

    # --------------------------------------------------------
    # Return case information for summary CSV.
    # --------------------------------------------------------

    return {

        "case": case_number,

        "image": image_name,

        "ground_truth": "|".join(ground_truth_labels),

        "predicted_class": predicted_class,

        "predicted_probability": probability,

        "correct_top_prediction": True,

        "comparison_file": output_path.name,

    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 65)

    print("CORRECTLY CLASSIFIED CHEST X-RAY TEST CASES")

    print("=" * 65)

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # Create output directory.
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load test dataset.
    # --------------------------------------------------------

    dataset = load_test_dataset()

    print("Test dataset size:", len(dataset))

    # --------------------------------------------------------
    # Load trained model.
    # --------------------------------------------------------

    model = load_trained_model()

    # --------------------------------------------------------
    # Find correctly classified cases.
    # --------------------------------------------------------

    correct_cases = find_correct_cases(
        model,
        dataset
    )

    if len(correct_cases) < NUMBER_OF_CASES:

        raise RuntimeError(
            f"Found only {len(correct_cases)} qualifying cases. "
            f"Required: {NUMBER_OF_CASES}. "
            "No images were generated."
        )

    # --------------------------------------------------------
    # Select first 20 qualifying cases.
    # --------------------------------------------------------

    selected_cases = correct_cases[:NUMBER_OF_CASES]

    print("\nSelected cases:", len(selected_cases))

    # --------------------------------------------------------
    # Initialize Grad-CAM.
    # --------------------------------------------------------

    gradcam = GradCAM(
        model=model,
        target_layer=model.layer3[-1]
    )

    results = []

    try:

        # ----------------------------------------------------
        # Generate comparison images.
        # ----------------------------------------------------

        for case_number, case in enumerate(
            selected_cases,
            start=1
        ):

            result = generate_comparison(
                gradcam=gradcam,
                dataset=dataset,
                case=case,
                case_number=case_number
            )

            results.append(result)

    finally:

        gradcam.remove_hooks()

    # --------------------------------------------------------
    # Save summary CSV.
    # --------------------------------------------------------

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Final report.
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("COMPARISON GENERATION COMPLETED")

    print("=" * 65)

    print("Generated images:", len(results))

    print("Output folder:", OUTPUT_DIR)

    print("Summary:", OUTPUT_DIR / "summary.csv")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":

    main()
