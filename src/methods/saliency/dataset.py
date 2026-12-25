
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from core import CLASS_TO_IDX, DISEASE_CLASSES, NUM_CLASSES, get_transforms


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = PROJECT_ROOT / "data" / "prepared"

IMAGE_DIR = DATASET_ROOT
SPLIT_DIR = DATASET_ROOT / "splits"


# --------------------------------------------------
# NIH ChestX-ray14 Dataset
# --------------------------------------------------

class NIHChestXrayDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_dir=IMAGE_DIR,
        transform=None,
    ):

        self.image_dir = Path(image_dir)
        self.csv_file = Path(csv_file)

        self.transform = (
            transform if transform is not None
            else get_transforms()
        )

        if not self.image_dir.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        if not self.csv_file.is_file():
            raise FileNotFoundError(
                f"Split CSV not found: {self.csv_file}"
            )

        # Load only the requested split.
        self.metadata = pd.read_csv(self.csv_file)

        required_columns = {
            "Image Index",
            "Finding Labels",
            "Patient ID",
            "image_path",
        }

        missing_columns = required_columns - set(
            self.metadata.columns
        )

        if missing_columns:
            raise ValueError(
                f"Missing CSV columns: {missing_columns}"
            )

        self.metadata["Image Index"] = (
            self.metadata["Image Index"].astype(str)
        )

        self.metadata["Finding Labels"] = (
            self.metadata["Finding Labels"].fillna("").astype(str)
        )

        if self.metadata["Image Index"].duplicated().any():
            raise ValueError(
                "Duplicate image entries found in split CSV."
            )

        if self.metadata.empty:
            raise RuntimeError(
                f"No images found in {self.csv_file}"
            )

        # Check that all images referenced by this split exist.
        self.metadata["resolved_image_path"] = self.metadata["image_path"].map(
            lambda item: (self.image_dir / str(item)).resolve()
        )
        missing_images = [p for p in self.metadata["resolved_image_path"] if not p.is_file()]

        if missing_images:
            raise FileNotFoundError(
                f"{len(missing_images)} images are missing. "
            f"First missing image: {missing_images[0]}"
            )

        # Encode labels once during initialization.
        self.targets = [
            self.encode_labels(labels)
            for labels in self.metadata["Finding Labels"]
        ]

    def __len__(self):
        return len(self.metadata)

    @staticmethod
    def encode_labels(finding_labels):

        target = torch.zeros(
            NUM_CLASSES,
            dtype=torch.float32,
        )

        labels = [
            label.strip()
            for label in finding_labels.split("|")
            if label.strip()
        ]

        if "No Finding" in labels:
            if len(labels) != 1:
                raise ValueError(
                    f"Invalid label combination: {finding_labels}"
                )

            return target

        for label in labels:

            if label not in CLASS_TO_IDX:
                raise ValueError(
                    f"Unknown disease label: {label}"
                )

            target[CLASS_TO_IDX[label]] = 1.0

        return target

    def __getitem__(self, index):

        row = self.metadata.iloc[index]

        image_path = Path(row["resolved_image_path"])

        with Image.open(image_path) as image:
            image = image.convert("L")
            image = self.transform(image)

        target = self.targets[index]

        return image, target
