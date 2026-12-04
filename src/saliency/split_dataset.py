
"""
Split the selected NIH ChestX-ray14 cohort into
training, validation, and testing sets.

Strategy:
    - 70% Training
    - 20% Validation
    - 10% Testing

Features:
    - Patient-level separation
    - Iterative multi-label stratification
    - Reproducible splitting
    - Dataset integrity verification
    - Disease distribution report
"""

from pathlib import Path

import numpy as np
import pandas as pd

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "data" / "my_dataset"

IMAGE_DIR = (
    DATASET_ROOT / "one_per_patient" / "images"
)

METADATA_FILE = (
    DATASET_ROOT
    / "one_per_patient"
    / "metadata"
    / "Data_Entry_2017.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "splits"

RANDOM_STATE = 42

TEST_SIZE = 0.10
VALIDATION_SIZE = 0.20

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

# No Finding is included as a stratification indicator,
# but it is not one of the 14 disease output classes.
STRATIFICATION_CLASSES = DISEASE_CLASSES + ["No Finding"]


# ============================================================
# Load and validate dataset
# ============================================================

def load_metadata():

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    print(f"Loading metadata: {METADATA_FILE}")

    df = pd.read_csv(METADATA_FILE)

    required_columns = {
        "Image Index",
        "Finding Labels",
        "Patient ID",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    df["Image Index"] = df["Image Index"].astype(str)
    df["Patient ID"] = df["Patient ID"].astype(str)
    df["Finding Labels"] = df["Finding Labels"].astype(str)

    # Collect available image filenames.
    available_images = {
        path.name
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
    }

    if not available_images:
        raise RuntimeError("No images found in image directory.")

    # Keep only metadata corresponding to selected images.
    df = df[
        df["Image Index"].isin(available_images)
    ].copy()

    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise RuntimeError(
            "No matching images found in metadata."
        )

    # Verify every image has a corresponding metadata row.
    matched_images = set(df["Image Index"])

    missing_metadata = available_images - matched_images

    if missing_metadata:
        raise ValueError(
            f"{len(missing_metadata)} images have no metadata."
        )

    # Check duplicate image entries.
    if df["Image Index"].duplicated().any():
        raise ValueError("Duplicate image entries found.")

    # Verify one image per patient.
    if df["Patient ID"].duplicated().any():
        raise ValueError(
            "Multiple selected images found for the same patient."
        )

    print(f"Selected images: {len(df):,}")
    print(f"Selected patients: {df['Patient ID'].nunique():,}")

    return df


# ============================================================
# Encode multi-label targets
# ============================================================

def encode_labels(df):

    targets = np.zeros(
        (len(df), len(STRATIFICATION_CLASSES)),
        dtype=np.int32
    )

    class_to_idx = {
        disease: index
        for index, disease in enumerate(
            STRATIFICATION_CLASSES
        )
    }

    for row_idx, finding_labels in enumerate(
        df["Finding Labels"]
    ):

        labels = [
            label.strip()
            for label in finding_labels.split("|")
        ]

        if "No Finding" in labels and len(labels) > 1:
            raise ValueError(
                f"Invalid label combination: {finding_labels}"
            )

        for label in labels:

            if label not in class_to_idx:
                raise ValueError(
                    f"Unknown disease label: {label}"
                )

            targets[
                row_idx,
                class_to_idx[label]
            ] = 1

    return targets


# ============================================================
# Iterative multi-label stratified splitting
# ============================================================

def stratified_split(df, targets):

    # --------------------------------------------------------
    # First split:
    # 90% Train + Validation
    # 10% Test
    # --------------------------------------------------------

    first_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_val_idx, test_idx = next(
        first_split.split(
            np.zeros(len(df)),
            targets
        )
    )

    # --------------------------------------------------------
    # Second split:
    # 80% Train
    # 20% Validation
    # within the remaining 90%.
    #
    # Therefore:
    # Train      = 70% overall
    # Validation = 20% overall
    # Test       = 10% overall
    # --------------------------------------------------------

    train_val_targets = targets[train_val_idx]

    second_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE
    )

    train_relative_idx, val_relative_idx = next(
        second_split.split(
            np.zeros(len(train_val_idx)),
            train_val_targets
        )
    )

    train_idx = train_val_idx[train_relative_idx]
    val_idx = train_val_idx[val_relative_idx]

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    return train_df, val_df, test_df


# ============================================================
# Verify dataset splits
# ============================================================

def verify_splits(
    original_df,
    train_df,
    val_df,
    test_df
):

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    # --------------------------------------------------------
    # Verify patient separation
    # --------------------------------------------------------

    patient_sets = {
        name: set(split_df["Patient ID"])
        for name, split_df in splits.items()
    }

    assert patient_sets["train"].isdisjoint(
        patient_sets["validation"]
    ), "Patient overlap between training and validation!"

    assert patient_sets["train"].isdisjoint(
        patient_sets["test"]
    ), "Patient overlap between training and testing!"

    assert patient_sets["validation"].isdisjoint(
        patient_sets["test"]
    ), "Patient overlap between validation and testing!"

    # --------------------------------------------------------
    # Verify image assignment
    # --------------------------------------------------------

    original_images = set(
        original_df["Image Index"]
    )

    all_split_images = pd.concat([
        train_df["Image Index"],
        val_df["Image Index"],
        test_df["Image Index"]
    ])

    assigned_images = set(all_split_images)

    assert original_images == assigned_images, (
        "Some images are missing or unexpected images were assigned."
    )

    assert len(all_split_images) == len(assigned_images), (
        "Duplicate images found across splits!"
    )

    assert (
        len(train_df) + len(val_df) + len(test_df)
        == len(original_df)
    ), "Dataset size mismatch!"

    print("\nAll split integrity checks passed.")

    print("Patient overlap: 0")
    print("Duplicate images: 0")
    print("Missing images: 0")

    return splits


# ============================================================
# Disease distribution report
# ============================================================

def create_distribution_report(splits):

    report = {}

    for disease in DISEASE_CLASSES + ["No Finding"]:

        report[disease] = {}

        for split_name, split_df in splits.items():

            count = split_df["Finding Labels"].apply(
                lambda labels: disease in labels.split("|")
            ).sum()

            report[disease][split_name] = int(count)

        # Calculate total number of positive samples.
        report[disease]["total"] = sum(
            report[disease][split_name]
            for split_name in splits
        )

    return pd.DataFrame.from_dict(
        report,
        orient="index"
    )


# ============================================================
# Save split CSV files
# ============================================================

def save_splits(splits):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filenames = {
        "train": "train.csv",
        "validation": "val.csv",
        "test": "test.csv",
    }

    for split_name, filename in filenames.items():

        output_path = OUTPUT_DIR / filename

        splits[split_name].to_csv(
            output_path,
            index=False
        )

        print(f"Saved: {output_path}")

    # Save disease distribution.
    distribution = create_distribution_report(splits)

    distribution_path = (
        OUTPUT_DIR / "disease_distribution.csv"
    )

    distribution.to_csv(distribution_path)

    print(f"Saved: {distribution_path}")

    return distribution


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("NIH ChestX-ray14 Dataset Splitting")
    print("=" * 60)

    # Step 1: Load dataset.
    df = load_metadata()

    # Step 2: Encode disease labels.
    print("\nEncoding disease labels...")

    targets = encode_labels(df)

    # Step 3: Generate splits.
    print("\nGenerating stratified splits...")

    train_df, val_df, test_df = stratified_split(
        df,
        targets
    )

    # Step 4: Verify splits.
    splits = verify_splits(
        df,
        train_df,
        val_df,
        test_df
    )

    # Step 5: Save CSV files.
    print("\nSaving dataset splits...")

    distribution = save_splits(splits)

    # Step 6: Print summary.
    print("\n" + "=" * 60)
    print("FINAL SPLIT SUMMARY")
    print("=" * 60)

    for name, split_df in splits.items():

        percentage = (
            len(split_df) / len(df)
        ) * 100

        print(
            f"{name.capitalize():12}: "
            f"{len(split_df):,} images "
            f"({percentage:.2f}%)"
        )

    print("-" * 60)

    print(
        f"{'Total':12}: {len(df):,} images (100%)"
    )

    print("\nDISEASE DISTRIBUTION")

    print(distribution.to_string())

    print("\n" + "=" * 60)
    print("DATASET SPLITTING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
