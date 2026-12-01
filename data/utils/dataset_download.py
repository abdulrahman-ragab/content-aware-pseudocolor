"""Download the pinned NIH dataset, or reuse an existing local ZIP."""

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Sequence
from zipfile import BadZipFile, ZipFile

from requests import RequestException


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "dataset" / "nih_chest_xray" / "data.zip"
DATASET = "nih-chest-xrays/data/3"


def _validate_archive(path: Path) -> None:
    with ZipFile(path) as archive:
        missing = {"Data_Entry_2017.csv", "BBox_List_2017.csv"} - set(
            archive.namelist()
        )
        if missing:
            raise ValueError(f"Dataset ZIP is missing required metadata: {sorted(missing)}")


def _download_from_kaggle(destination: Path) -> None:
    # Import lazily so cached archives can be used without Kaggle authentication.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        DATASET, path=str(destination), force=True, quiet=False, unzip=False
    )


def download_dataset(archive_path: Path = DEFAULT_ARCHIVE) -> Path:
    """Download version 3 atomically; reuse a structurally valid cached archive.

    Authentication is delegated to Kaggle's supported environment/configuration
    mechanisms. Existing archives are assumed to be from the documented source;
    extraction verifies each member's CRC.
    """
    archive_path = archive_path.expanduser().resolve()
    if archive_path.exists():
        _validate_archive(archive_path)
        LOGGER.info("Reusing existing dataset archive: %s", archive_path)
        return archive_path

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".nih-download-", dir=archive_path.parent
    ) as temporary:
        destination = Path(temporary)
        LOGGER.info("Downloading Kaggle dataset %s", DATASET)
        _download_from_kaggle(destination)
        downloaded = destination / "data.zip"
        _validate_archive(downloaded)
        if archive_path.exists():
            raise FileExistsError(f"Archive appeared during download: {archive_path}")
        downloaded.rename(archive_path)
    LOGGER.info("Downloaded dataset archive: %s", archive_path)
    return archive_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        download_dataset(args.archive)
    except (OSError, ValueError, RuntimeError, BadZipFile, RequestException) as error:
        LOGGER.error("Dataset download failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
