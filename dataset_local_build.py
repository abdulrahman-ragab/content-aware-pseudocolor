"""Download, extract, and build the same disjoint NIH cohorts on a local machine."""

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from src.dataImport.dataset_manager import (
    DATASET_ERRORS,
    DEFAULT_EXTRACTED,
    DEFAULT_KAGGLE_ARCHIVE as DEFAULT_ARCHIVE,
    DEFAULT_OUTPUT,
    DatasetManager,
)


LOGGER = logging.getLogger(__name__)


def build_local_dataset(
    archive_path: Path = DEFAULT_ARCHIVE,
    extracted_dir: Path = DEFAULT_EXTRACTED,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, int]:
    """Run all three stages without modifying an existing custom dataset."""
    manager = DatasetManager(
        "kaggle", output_dir=output_dir, archive=archive_path, extracted_dir=extracted_dir
    )
    manager.create()
    manifest_path = manager.output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("summary"), dict):
        raise ValueError(f"Invalid dataset manifest (missing summary): {manifest_path}")
    return manifest["summary"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--extracted-dir", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = build_local_dataset(args.archive, args.extracted_dir, args.output_dir)
    except DATASET_ERRORS as error:
        LOGGER.error("Local dataset build failed: %s", error)
        return 1
    LOGGER.info("Local dataset is ready: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
