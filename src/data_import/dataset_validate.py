"""Validate a prepared my_dataset folder produced by dataset_build or Google Drive."""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Sequence

from .dataset_build import (
    DEFAULT_OUTPUT,
    REQUIRED_BBOX_COLUMNS,
    REQUIRED_ENTRY_COLUMNS,
    read_csv_header,
    validate_image_index,
)


LOGGER = logging.getLogger(__name__)
BBOX_COHORT = "bounding_box_images"
PATIENT_COHORT = "one_per_patient"
ENTRY_CSV = "Data_Entry_2017.csv"
BBOX_CSV = "BBox_List_2017.csv"
# Paths (relative to the dataset root) that identify a prepared dataset.
REQUIRED_FILES = (
    f"{BBOX_COHORT}/metadata/{ENTRY_CSV}",
    f"{BBOX_COHORT}/metadata/{BBOX_CSV}",
    f"{PATIENT_COHORT}/metadata/{ENTRY_CSV}",
)


def _read_image_names(path: Path, required: set[str], unique: bool) -> tuple[set[str], int]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        read_csv_header(reader, required, path)
        names: set[str] = set()
        rows = 0
        for row in reader:
            name = row["Image Index"] or ""
            validate_image_index(name, path)
            if unique and name in names:
                raise ValueError(f"Duplicate Image Index in {path}: {name}")
            names.add(name)
            rows += 1
    return names, rows


def _image_files(folder: Path) -> set[str]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    return {path.name for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".png"}


def _compare(expected: set[str], actual: set[str], description: str) -> None:
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValueError(
            f"{description}: {len(missing)} listed images missing "
            f"(e.g. {sorted(missing)[:3]}), {len(extra)} unlisted images "
            f"(e.g. {sorted(extra)[:3]})."
        )


def validate_prepared_dataset(dataset_dir: Path = DEFAULT_OUTPUT) -> dict[str, int]:
    """Check cohort folders, metadata, image correspondence, and disjointness."""
    root = dataset_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Prepared dataset not found: {root}")
    for relative in REQUIRED_FILES:
        if not (root / relative).is_file():
            raise FileNotFoundError(f"Prepared dataset is missing {relative}: {root}")

    bbox_root = root / BBOX_COHORT
    patient_root = root / PATIENT_COHORT
    bbox_names, _ = _read_image_names(
        bbox_root / "metadata" / ENTRY_CSV, REQUIRED_ENTRY_COLUMNS, unique=True
    )
    annotated, annotation_rows = _read_image_names(
        bbox_root / "metadata" / BBOX_CSV, REQUIRED_BBOX_COLUMNS, unique=False
    )
    patient_names, _ = _read_image_names(
        patient_root / "metadata" / ENTRY_CSV, REQUIRED_ENTRY_COLUMNS, unique=True
    )
    _compare(bbox_names, annotated, f"{BBOX_COHORT} annotations vs metadata")
    _compare(bbox_names, _image_files(bbox_root / "images"), f"{BBOX_COHORT} images")
    _compare(
        patient_names, _image_files(patient_root / "images"), f"{PATIENT_COHORT} images"
    )
    overlap = bbox_names & patient_names
    if overlap:
        raise ValueError(f"Cohorts must be disjoint; overlap: {sorted(overlap)[:5]}")

    summary = {
        "bounding_box_images": len(bbox_names),
        "bounding_box_annotation_rows": annotation_rows,
        "one_per_patient_images": len(patient_names),
        "cohort_overlap": 0,
    }
    # The builder writes manifest.json; archives prepared earlier may omit it.
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        recorded = json.loads(manifest_path.read_text(encoding="utf-8")).get("summary", {})
        for key, value in summary.items():
            if key in recorded and recorded[key] != value:
                raise ValueError(
                    f"manifest.json records {key}={recorded[key]}, found {value}."
                )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = validate_prepared_dataset(args.dataset_dir)
    except (OSError, ValueError, csv.Error, json.JSONDecodeError) as error:
        LOGGER.error("Dataset validation failed: %s", error)
        return 1
    LOGGER.info("Prepared dataset is valid: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
