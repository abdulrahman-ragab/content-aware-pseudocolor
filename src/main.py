"""Content-aware pseudocolor command-line application.

Examples (from the repository root):
  python -m src.main dataset prepare --source drive --drive-url <share-link>
  python -m src.main dataset prepare --source kaggle
  python -m src.main dataset validate
  python -m src.main run --input data/my_dataset/one_per_patient/images --output-dir data/processed/runs/viridis
  python -m src.main run --input data/my_dataset/bounding_box_images/images --output-dir data/processed/runs/both --method viridis --method saliency
"""

import argparse
import logging
from pathlib import Path
from typing import Sequence

if __package__:
    from .application import DEFAULT_WORKERS, METHODS, RUN_ERRORS, RunRequest, run_application
    from .method_registry import MethodOptions
    from .data_import.dataset_manager import (
        DATASET_ERRORS, DEFAULT_DRIVE_ARCHIVE, DEFAULT_EXTRACTED,
        DEFAULT_KAGGLE_ARCHIVE, DEFAULT_OUTPUT, DRIVE_URL_ENV, PROJECT_ROOT,
        DatasetManager,
    )
else:
    from application import DEFAULT_WORKERS, METHODS, RUN_ERRORS, RunRequest, run_application
    from method_registry import MethodOptions
    from data_import.dataset_manager import (
        DATASET_ERRORS, DEFAULT_DRIVE_ARCHIVE, DEFAULT_EXTRACTED,
        DEFAULT_KAGGLE_ARCHIVE, DEFAULT_OUTPUT, DRIVE_URL_ENV, PROJECT_ROOT,
        DatasetManager,
    )


LOGGER = logging.getLogger("content_aware_pseudocolor")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="content-aware-pseudocolor",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset", help="Get and check my_dataset.")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)

    prepare = dataset_commands.add_parser(
        "prepare",
        help="Download my_dataset.zip from Google Drive, or build it from Kaggle.",
    )
    prepare.add_argument(
        "--source",
        choices=("drive", "kaggle"),
        required=True,
        help="drive: prepared my_dataset.zip; kaggle: full NIH dataset, then build.",
    )
    prepare.add_argument(
        "--drive-url",
        help="Drive share link or file ID ('Anyone with the link'); "
        f"defaults to the {DRIVE_URL_ENV} environment variable.",
    )
    prepare.add_argument(
        "--archive",
        type=Path,
        help="Downloaded ZIP location, reused if present (defaults: "
        f"drive={DEFAULT_DRIVE_ARCHIVE.relative_to(PROJECT_ROOT)}, "
        f"kaggle={DEFAULT_KAGGLE_ARCHIVE.relative_to(PROJECT_ROOT)}).",
    )
    prepare.add_argument(
        "--extracted-dir",
        type=Path,
        default=DEFAULT_EXTRACTED,
        help="Kaggle only: extraction folder for the full dataset.",
    )
    prepare.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)

    validate = dataset_commands.add_parser("validate", help="Validate a prepared dataset.")
    validate.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT)

    run = commands.add_parser("run", help="Apply pseudocolor methods to a PNG or a folder.")
    run.add_argument(
        "--input", type=Path, required=True,
        help="A PNG image or a folder searched recursively for PNGs.",
    )
    run.add_argument(
        "--output-dir", type=Path, required=True, help="New or empty output folder."
    )
    run.add_argument(
        "--method", choices=sorted(METHODS), action="append", default=None,
        help="Pseudocolor method to apply; repeat to select multiple methods.",
    )
    run.add_argument(
        "--gallery-size", type=int, default=10,
        help="Number of leading images with a comparison panel per method.",
    )
    run.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help="Images processed in parallel (default: %(default)s).",
    )
    run.add_argument(
        "--checkpoint", type=Path, default=MethodOptions().saliency_checkpoint,
        help="Saliency only: trained ResNet50 checkpoint (default: "
        f"{MethodOptions().saliency_checkpoint.relative_to(PROJECT_ROOT)}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.command == "run":
        return _run(args)
    try:
        if args.dataset_command == "prepare":
            manager = DatasetManager(
                source=args.source,
                output_dir=args.output_dir,
                archive=args.archive,
                extracted_dir=args.extracted_dir,
                drive_url=args.drive_url,
            )
            summary = manager.ensure()
            location = manager.output_dir
        else:
            summary = DatasetManager.validate_path(args.dataset_dir)
            location = args.dataset_dir
    except DATASET_ERRORS as error:
        LOGGER.error("Dataset %s failed: %s", args.dataset_command, error)
        return 1
    LOGGER.info("Dataset ready at %s: %s", location.expanduser().resolve(), summary)
    return 0


def _run(args: argparse.Namespace) -> int:
    request = RunRequest(
        input_path=args.input,
        output_dir=args.output_dir,
        methods=tuple(args.method or ("viridis",)),
        gallery_size=args.gallery_size,
        workers=args.workers,
        options=MethodOptions(saliency_checkpoint=args.checkpoint),
    )
    try:
        run_application(request)
    except RUN_ERRORS as error:
        LOGGER.error("Run failed: %s Any partial outputs are incomplete.", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
