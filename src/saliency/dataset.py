
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "data" / "my_dataset"

IMAGE_DIR = (
    DATASET_ROOT / "one_per_patient" / "images"
)

SPLIT_DIR = Path(__file__).resolve().parent / "splits"


# --------------------------------------------------
# Disease categories
# --------------------------------------------------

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

CLASS_TO_IDX = {
    disease: index
    for index, disease in enumerate(DISEASE_CLASSES)
}


# --------------------------------------------------
# Image transformations
# --------------------------------------------------

def get_transforms():

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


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

        if self.metadata["Patient ID"].duplicated().any():
            raise ValueError(
                "Multiple images from the same patient "
                "found in this split."
            )

        if self.metadata.empty:
            raise RuntimeError(
                f"No images found in {self.csv_file}"
            )

        # Check that all images referenced by this split exist.
        missing_images = [
            filename
            for filename in self.metadata["Image Index"]
            if not (self.image_dir / filename).is_file()
        ]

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

        image_name = row["Image Index"]
        image_path = self.image_dir / image_name

        with Image.open(image_path) as image:
            image = image.convert("L")
            image = self.transform(image)

        target = self.targets[index]

        return image, target
