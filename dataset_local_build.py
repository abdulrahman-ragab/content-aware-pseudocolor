"""Download, extract, and build the same disjoint NIH cohorts on a local machine."""

import argparse
import csv
import logging
import zlib
from pathlib import Path
from typing import Sequence
from zipfile import BadZipFile

from requests import RequestException

from data.utils.dataset_build import DEFAULT_OUTPUT, build_dataset
from data.utils.dataset_download import DEFAULT_ARCHIVE, download_dataset
from data.utils.dataset_extract import DEFAULT_EXTRACTED, extract_archive


LOGGER = logging.getLogger(__name__)


def build_local_dataset(
    archive_path: Path = DEFAULT_ARCHIVE,
    extracted_dir: Path = DEFAULT_EXTRACTED,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, int]:
    """Run all three stages without modifying an existing custom dataset."""
    archive_path = archive_path.expanduser().resolve()
    extracted_dir = extracted_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Custom dataset already exists: {output_dir}. "
            "Choose a new --output-dir; existing data will not be overwritten."
        )
    if (
        extracted_dir == output_dir
        or extracted_dir in output_dir.parents
        or output_dir in extracted_dir.parents
        or archive_path == output_dir
        or output_dir in archive_path.parents
    ):
        raise ValueError("Custom dataset output must not overlap the archive or extraction.")
    LOGGER.info("Stage 1/3: downloading or reusing the dataset ZIP")
    archive = download_dataset(archive_path)
    LOGGER.info("Stage 2/3: extracting or verifying cached files")
    extract_archive(archive, extracted_dir)
    LOGGER.info("Stage 3/3: building disjoint image cohorts")
    return build_dataset(extracted_dir, output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--extracted-dir", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = build_local_dataset(args.archive, args.extracted_dir, args.output_dir)
    except (
        OSError, ValueError, RuntimeError, csv.Error, BadZipFile,
        zlib.error, EOFError, RequestException,
    ) as error:
        LOGGER.error("Local dataset build failed: %s", error)
        return 1
    LOGGER.info("Local dataset is ready: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
