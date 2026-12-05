
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
)

from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights

from dataset import (
    NIHChestXrayDataset,
    DISEASE_CLASSES,
    NUM_CLASSES,
    SPLIT_DIR,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

PATIENCE = 5
NUM_WORKERS = 4

THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_resnet50.pth"


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Model
# ============================================================

def build_model(pretrained=True):
    """
    Build a ResNet50 model with a 14-class output layer.

    The model returns raw logits.
    Sigmoid is applied later when calculating probabilities.
    """

    weights = (
        ResNet50_Weights.DEFAULT
        if pretrained
        else None
    )

    model = resnet50(weights=weights)

    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        NUM_CLASSES
    )

    return model


# ============================================================
# Dataset and DataLoaders
# ============================================================

def create_dataloaders():

    train_csv = SPLIT_DIR / "train.csv"
    val_csv = SPLIT_DIR / "val.csv"
    test_csv = SPLIT_DIR / "test.csv"

    for csv_file in (train_csv, val_csv, test_csv):
        if not csv_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {csv_file}"
            )

    train_dataset = NIHChestXrayDataset(
        csv_file=train_csv
    )

    val_dataset = NIHChestXrayDataset(
        csv_file=val_csv
    )

    test_dataset = NIHChestXrayDataset(
        csv_file=test_csv
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    return (
        train_dataset,
        train_loader,
        val_loader,
        test_loader,
    )


# ============================================================
# Loss Function
# ============================================================

def calculate_pos_weight(train_dataset):
    """
    Calculate positive weights using training labels only.

    pos_weight = number of negative samples / number of
                 positive samples

    This helps compensate for class imbalance.
    """

    targets = torch.stack(train_dataset.targets)

    positive_counts = targets.sum(dim=0)

    negative_counts = len(targets) - positive_counts

    pos_weight = (
        negative_counts /
        positive_counts.clamp(min=1)
    )

    return pos_weight.to(DEVICE)


def create_criterion(train_dataset):

    pos_weight = calculate_pos_weight(train_dataset)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    return criterion


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(targets, probabilities):
    """
    Calculate per-class AUROC, macro AUROC,
    and micro F1 score.

    Classes with only one target value in the evaluated
    split are skipped for AUROC.
    """

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    per_class_auc = {}

    for index, disease in enumerate(DISEASE_CLASSES):

        y_true = targets[:, index]
        y_score = probabilities[:, index]

        if len(np.unique(y_true)) < 2:
            per_class_auc[disease] = np.nan
            continue

        per_class_auc[disease] = roc_auc_score(
            y_true,
            y_score
        )

    valid_auc = [
        value
        for value in per_class_auc.values()
        if not np.isnan(value)
    ]

    macro_auc = (
        float(np.mean(valid_auc))
        if valid_auc
        else float("nan")
    )

    micro_f1 = f1_score(
        targets.flatten(),
        predictions.flatten(),
        zero_division=0,
    )

    return {
        "per_class_auc": per_class_auc,
        "macro_auc": macro_auc,
        "micro_f1": micro_f1,
    }


# ============================================================
# Training and Evaluation
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    running_loss = 0.0

    for images, targets in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        targets = targets.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(
            logits,
            targets
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * images.size(0)
        )

    epoch_loss = running_loss / len(loader.dataset)

    return epoch_loss


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
):

    model.eval()

    running_loss = 0.0

    all_targets = []
    all_probabilities = []

    for images, targets in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        targets_device = targets.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        loss = criterion(
            logits,
            targets_device
        )

        probabilities = torch.sigmoid(logits)

        running_loss += (
            loss.item() * images.size(0)
        )

        all_targets.append(
            targets.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    epoch_loss = running_loss / len(loader.dataset)

    all_targets = np.concatenate(
        all_targets,
        axis=0
    )

    all_probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    metrics = calculate_metrics(
        all_targets,
        all_probabilities
    )

    metrics["loss"] = epoch_loss

    return metrics


# ============================================================
# Training Loop
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_val_auc = -float("inf")
    epochs_without_improvement = 0

    history = []

    for epoch in range(EPOCHS):

        print("\n" + "=" * 65)
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print("=" * 65)

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
        )

        val_auc = val_metrics["macro_auc"]

        print(f"Train Loss : {train_loss:.4f}")
        print(f"Val Loss   : {val_metrics['loss']:.4f}")
        print(f"Val AUROC  : {val_auc:.4f}")
        print(f"Val F1     : {val_metrics['micro_f1']:.4f}")

        scheduler.step(val_auc)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning Rate: {current_lr:.2e}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_macro_auc": val_auc,
            "val_micro_f1": val_metrics["micro_f1"],
            "learning_rate": current_lr,
        })

        # Save the best model based on validation macro AUROC.
        if np.isfinite(val_auc) and val_auc > best_val_auc:

            best_val_auc = val_auc

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_macro_auc": best_val_auc,
                    "disease_classes": DISEASE_CLASSES,
                },
                BEST_MODEL_PATH,
            )

            print("Best model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No validation AUROC improvement: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    history_df = pd.DataFrame(history)

    history_path = RESULTS_DIR / "training_history.csv"

    history_df.to_csv(
        history_path,
        index=False
    )

    print(f"\nTraining history saved to: {history_path}")
    print(f"Best validation AUROC: {best_val_auc:.4f}")

    return history_df


# ============================================================
# Test Evaluation
# ============================================================

def test_model(
    model,
    test_loader,
    criterion,
):

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model checkpoint not found: {BEST_MODEL_PATH}"
        )

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        "\nLoaded best checkpoint from epoch "
        f"{checkpoint['epoch']}"
    )

    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
    )

    print("\n" + "=" * 65)
    print("TEST RESULTS")
    print("=" * 65)

    print(f"Test Loss  : {test_metrics['loss']:.4f}")
    print(f"Macro AUROC: {test_metrics['macro_auc']:.4f}")
    print(f"Micro F1   : {test_metrics['micro_f1']:.4f}")

    print("\nPer-class AUROC:")

    results = []

    for disease, auc in test_metrics["per_class_auc"].items():

        if np.isnan(auc):
            print(f"{disease:22s}: N/A")
        else:
            print(f"{disease:22s}: {auc:.4f}")

        results.append({
            "disease": disease,
            "auroc": auc,
        })

    results_df = pd.DataFrame(results)

    results_path = RESULTS_DIR / "test_metrics.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    summary_path = RESULTS_DIR / "test_summary.csv"

    pd.DataFrame([{
        "test_loss": test_metrics["loss"],
        "macro_auc": test_metrics["macro_auc"],
        "micro_f1": test_metrics["micro_f1"],
    }]).to_csv(
        summary_path,
        index=False
    )

    print(f"\nTest metrics saved to: {results_path}")


# ============================================================
# Main
# ============================================================

def main():

    set_seed(42)

    print("=" * 65)
    print("NIH CHEST X-RAY CLASSIFICATION")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Number of classes: {NUM_CLASSES}")

    (
        train_dataset,
        train_loader,
        val_loader,
        test_loader,
    ) = create_dataloaders()

    print("\nDataset sizes:")
    print(f"Train      : {len(train_dataset):,}")
    print(f"Validation : {len(val_loader.dataset):,}")
    print(f"Test       : {len(test_loader.dataset):,}")

    print("\nBuilding ResNet50...")

    model = build_model(
        pretrained=True
    ).to(DEVICE)

    criterion = create_criterion(
        train_dataset
    )

    print("\nStarting training...")

    train_model(
        model,
        train_loader,
        val_loader,
        criterion,
    )

    print("\nEvaluating on the test set...")

    test_model(
        model,
        test_loader,
        criterion,
    )

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
