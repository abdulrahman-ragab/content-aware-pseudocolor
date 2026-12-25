"""Build the prepared project dataset and its image-index CSV."""

import argparse
import csv
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

from tqdm import tqdm

if __package__:
    from ._paths import (
        DEFAULT_EXTRACTED as DEFAULT_SOURCE, DEFAULT_OUTPUT, PROJECT_ROOT,
        require_new_output,
    )
else:
    from _paths import (
        DEFAULT_EXTRACTED as DEFAULT_SOURCE, DEFAULT_OUTPUT, PROJECT_ROOT,
        require_new_output,
    )


LOGGER = logging.getLogger(__name__)
REQUIRED_ENTRY_COLUMNS = {"Image Index", "Patient ID", "Follow-up #"}
REQUIRED_BBOX_COLUMNS = {"Image Index", "Finding Label"}


def read_csv_header(reader: csv.DictReader, required: set[str], path: Path) -> list[str]:
    if reader.fieldnames is None:
        raise ValueError(f"CSV has no header: {path}")
    fields = [field for field in reader.fieldnames if field]
    missing = required - set(fields)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return fields


def validate_image_index(image_name: str, path: Path) -> None:
    if not image_name or Path(image_name).name != image_name:
        raise ValueError(f"Invalid Image Index in {path}: {image_name!r}")


def _find_images(source_root: Path) -> dict[str, Path]:
    image_folders = sorted(source_root.glob("images_*"))
    if not image_folders:
        raise FileNotFoundError(f"No images_* folders found under {source_root}")

    images: dict[str, Path] = {}
    for folder in image_folders:
        for path in sorted((folder / "images").glob("*.png")):
            if path.name in images:
                raise ValueError(f"Duplicate image filename found: {path.name}")
            images[path.name] = path
    if not images:
        raise FileNotFoundError(f"No PNG images found under {source_root}")
    return images


def _read_bbox_rows(path: Path) -> tuple[list[str], set[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = read_csv_header(reader, REQUIRED_BBOX_COLUMNS, path)
        rows = [
            {field: row.get(field, "") or "" for field in fields}
            for row in reader
        ]
    image_names = {row["Image Index"] for row in rows}
    if "" in image_names:
        raise ValueError(f"Blank Image Index found in {path}")
    return fields, image_names, rows


def _select_non_bbox_image_per_patient(
    path: Path, bbox_names: set[str]
) -> tuple[dict[str, dict[str, str]], int]:
    selected: dict[str, tuple[int, str, dict[str, str]]] = {}
    all_names: set[str] = set()
    patient_ids: set[str] = set()
    bbox_patient_ids: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        read_csv_header(reader, REQUIRED_ENTRY_COLUMNS, path)
        for row in reader:
            if row.get("Image Index") in bbox_names:
                bbox_patient_ids.add(row.get("Patient ID", ""))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = read_csv_header(reader, REQUIRED_ENTRY_COLUMNS, path)
        for source_row in reader:
            row = {field: source_row.get(field, "") or "" for field in fields}
            image_name = row["Image Index"]
            patient_id = row["Patient ID"]
            validate_image_index(image_name, path)
            if not patient_id:
                raise ValueError(f"Blank Patient ID for {image_name} in {path}")
            if image_name in all_names:
                raise ValueError(f"Duplicate Image Index in {path}: {image_name}")
            all_names.add(image_name)
            patient_ids.add(patient_id)

            # Box images have priority for a patient. Do not add a non-box
            # image for any patient already represented in the box cohort.
            if image_name in bbox_names or patient_id in bbox_patient_ids:
                continue
            try:
                follow_up = int(row["Follow-up #"])
            except ValueError as error:
                raise ValueError(
                    f"Invalid Follow-up # for {image_name}: {row['Follow-up #']!r}"
                ) from error

            candidate = (follow_up, image_name, row)
            current = selected.get(patient_id)
            if current is None or candidate[:2] < current[:2]:
                selected[patient_id] = candidate

    missing_bbox_metadata = bbox_names - all_names
    if missing_bbox_metadata:
        raise ValueError(
            "Bounding-box images missing from Data_Entry_2017.csv: "
            f"{sorted(missing_bbox_metadata)[:5]}"
        )

    rows_by_image = {
        candidate[1]: candidate[2] for candidate in selected.values()
    }
    return rows_by_image, len(patient_ids) - len(selected)


def _write_filtered_csv(
    source_path: Path,
    destination: Path,
    required_columns: set[str],
    selected_names: set[str],
) -> int:
    with source_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = read_csv_header(reader, required_columns, source_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with destination.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for source_row in reader:
                if source_row.get("Image Index") in selected_names:
                    writer.writerow(
                        {field: source_row.get(field, "") or "" for field in fields}
                    )
                    count += 1
    if count != len(selected_names):
        raise ValueError(
            f"Metadata row count mismatch in {source_path}: "
            f"expected {len(selected_names)}, wrote {count}."
        )
    return count


def _write_bounding_boxes(
    source_path: Path, destination: Path, selected_names: set[str]
) -> int:
    fields, _, rows = _read_bbox_rows(source_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    selected_rows = [row for row in rows if row["Image Index"] in selected_names]
    with destination.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected_rows)
    if {row["Image Index"] for row in selected_rows} != selected_names:
        raise ValueError("Not every selected bounding-box image has an annotation row.")
    return len(selected_rows)


def _copy_images(
    filenames: set[str], image_lookup: dict[str, Path], destination: Path, label: str
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for filename in tqdm(sorted(filenames), desc=label, unit="image"):
        shutil.copy2(image_lookup[filename], destination / filename)


def build_dataset(
    source_root: Path = DEFAULT_SOURCE, output_root: Path = DEFAULT_OUTPUT
) -> dict[str, int]:
    """Create the two disjoint cohorts and their matching metadata."""
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Extracted dataset directory not found: {source_root}")
    output_names = ("bounding_box_images", "one_per_patient", "project_images.csv", "manifest.json")
    existing_outputs = [output_root / name for name in output_names if (output_root / name).exists()]
    if existing_outputs:
        raise FileExistsError(
            "Prepared dataset outputs already exist; choose a new output folder "
            "or move these paths first: " + ", ".join(map(str, existing_outputs))
        )
    if (
        source_root == output_root
        or source_root in output_root.parents
        or output_root in source_root.parents
    ):
        raise ValueError("Source and output directories must not overlap.")

    entry_path = source_root / "Data_Entry_2017.csv"
    bbox_path = source_root / "BBox_List_2017.csv"
    for path in (entry_path, bbox_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required metadata file not found: {path}")

    _, bbox_names, _ = _read_bbox_rows(bbox_path)
    one_per_patient_rows, excluded_patient_count = (
        _select_non_bbox_image_per_patient(entry_path, bbox_names)
    )
    patient_names = set(one_per_patient_rows)
    overlap = bbox_names & patient_names
    if overlap:
        raise ValueError(
            "Cohorts must be disjoint; overlap found: "
            f"{sorted(overlap)[:5]}"
        )

    image_lookup = _find_images(source_root)
    required_names = bbox_names | patient_names
    missing_images = required_names - image_lookup.keys()
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} selected images are missing; "
            f"examples: {sorted(missing_images)[:5]}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}-staging-", dir=output_root.parent
    ) as temporary:
        staging_root = Path(temporary)
        bbox_root = staging_root / "bounding_box_images"
        patient_root = staging_root / "one_per_patient"

        _copy_images(
            bbox_names, image_lookup, bbox_root / "images", "Bounding-box images"
        )
        _copy_images(
            patient_names, image_lookup, patient_root / "images", "One per patient"
        )

        bbox_metadata = bbox_root / "metadata"
        patient_metadata = patient_root / "metadata"
        bbox_metadata.mkdir(parents=True, exist_ok=True)
        patient_metadata.mkdir(parents=True, exist_ok=True)

        bbox_entry_count = _write_filtered_csv(
            entry_path,
            bbox_metadata / "Data_Entry_2017.csv",
            REQUIRED_ENTRY_COLUMNS,
            bbox_names,
        )
        patient_entry_count = _write_filtered_csv(
            entry_path,
            patient_metadata / "Data_Entry_2017.csv",
            REQUIRED_ENTRY_COLUMNS,
            patient_names,
        )
        bbox_row_count = _write_bounding_boxes(
            bbox_path, bbox_metadata / "BBox_List_2017.csv", bbox_names
        )

        # Canonical project index: all selected box images plus selected
        # one-per-patient non-box images, with source metadata and box flag.
        with entry_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            project_fields = list(reader.fieldnames or [])
            project_rows = [row for row in reader if row.get("Image Index") in required_names]
        bbox_fields, _, bbox_rows = _read_bbox_rows(bbox_path)
        bbox_by_name = {}
        for row in bbox_rows:
            bbox_by_name.setdefault(row["Image Index"], []).append(row)
        index_path = staging_root / "project_images.csv"
        extra_fields = ["is_bounding_box", "image_path", "bbox_annotations"]
        with index_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=project_fields + extra_fields)
            writer.writeheader()
            for row in project_rows:
                name = row["Image Index"]
                is_box = name in bbox_names
                row.update({
                    "is_bounding_box": str(is_box).lower(),
                    "image_path": str(Path("bounding_box_images" if is_box else "one_per_patient") / "images" / name),
                    "bbox_annotations": json.dumps(bbox_by_name.get(name, [])),
                })
                writer.writerow(row)

        summary = {
            "bounding_box_images": len(bbox_names),
            "bounding_box_annotation_rows": bbox_row_count,
            "one_per_patient_images": len(patient_names),
            "patients_without_non_bbox_image": excluded_patient_count,
            "cohort_overlap": len(bbox_names & patient_names),
        }
        for folder, description, details in [
            (
                bbox_metadata,
                "Images with bounding-box annotations",
                f"Images: {bbox_entry_count}\nBounding-box rows: {bbox_row_count}",
            ),
            (
                patient_metadata,
                "Earliest non-bounding-box image available per patient",
                (
                    f"Images selected: {patient_entry_count}\n"
                    "Patients omitted because all their images are in the "
                    f"bounding-box cohort: {excluded_patient_count}"
                ),
            ),
        ]:
            (folder / "README.txt").write_text(
                "Source: NIH Chest X-rays dataset, Data_Entry_2017.csv and "
                "BBox_List_2017.csv.\n"
                f"Selection: {description}.\n{details}\n"
                "Cohorts are disjoint by Image Index. Patient identifiers are "
                "retained in the metadata for grouping and must not be used to "
                "re-identify individuals. Patients can occur in both cohorts; "
                "split by Patient ID across both folders to prevent leakage.\n"
                "One-per-patient selection: exclude every bounding-box image, "
                "then select lowest integer Follow-up #, breaking ties by "
                "Image Index.\n",
                encoding="utf-8",
            )

        (staging_root / "manifest.json").write_text(
            json.dumps(
                {
                    "selection": "lowest Follow-up # then Image Index, excluding bbox images",
                    "summary": summary,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        if summary["cohort_overlap"] != 0:
            raise ValueError("Internal check failed: output cohorts overlap.")
        for name in output_names:
            source = staging_root / name
            if source.exists():
                destination = output_root / name
                if destination.exists():
                    raise FileExistsError(f"Output appeared during build; not overwriting: {destination}")
                source.rename(destination)

    LOGGER.info("Created dataset at %s: %s", output_root, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Directory containing extracted images and NIH metadata CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New output directory for the disjoint cohorts.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        build_dataset(args.source_dir, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        LOGGER.error("Dataset build failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
