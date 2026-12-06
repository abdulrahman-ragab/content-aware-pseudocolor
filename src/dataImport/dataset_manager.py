"""Fetch, prepare, and validate the project's my_dataset cohorts."""

import csv
import json
import logging
import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

from requests import RequestException

from ._paths import (
    DEFAULT_ARCHIVE as DEFAULT_KAGGLE_ARCHIVE,
    DEFAULT_DRIVE_ARCHIVE,
    DEFAULT_EXTRACTED,
    DEFAULT_OUTPUT,
    PROJECT_ROOT,
    require_new_output,
)
from .dataset_build import build_dataset
from .dataset_download import download_dataset
from .dataset_extract import extract_archive
from .dataset_gdrive import (
    download_drive_archive,
    install_prepared_archive,
    parse_drive_file_id,
)
from .dataset_validate import validate_prepared_dataset


LOGGER = logging.getLogger(__name__)
DRIVE_URL_ENV = "MY_DATASET_DRIVE_URL"
Source = Literal["drive", "kaggle"]
DATASET_ERRORS = (
    OSError, ValueError, RuntimeError, BadZipFile, zlib.error, EOFError,
    csv.Error, json.JSONDecodeError, RequestException,
)


@dataclass
class DatasetManager:
    """Obtain my_dataset from one explicitly chosen source.

    - ``drive``: download the prepared ``my_dataset.zip`` (shared as "Anyone with
      the link") and install it.
    - ``kaggle``: download the full NIH dataset, extract it, and build the cohorts.

    ``ensure()`` runs the whole workflow or reuses an existing dataset;
    ``create()`` always creates a new one. ``fetch()``, ``prepare()``, and
    ``validate()`` run individual steps. An existing output is never overwritten,
    and a failed Drive download never falls back to Kaggle.
    """

    source: Source
    output_dir: Path = DEFAULT_OUTPUT
    archive: Path | None = None
    extracted_dir: Path = DEFAULT_EXTRACTED
    drive_url: str | None = None
    drive_file_id: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.source not in ("drive", "kaggle"):
            raise ValueError(f"Unknown dataset source: {self.source!r}")
        if self.source == "kaggle" and self.drive_url:
            raise ValueError("A Google Drive link applies only to the drive source.")
        if self.source == "drive":
            self.drive_url = self.drive_url or os.environ.get(DRIVE_URL_ENV) or None
            if self.drive_url:
                self.drive_file_id = parse_drive_file_id(self.drive_url)
        default_archive = (
            DEFAULT_DRIVE_ARCHIVE if self.source == "drive" else DEFAULT_KAGGLE_ARCHIVE
        )
        self.archive = Path(self.archive or default_archive).expanduser().resolve()
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        self.extracted_dir = Path(self.extracted_dir).expanduser().resolve()

    @property
    def archive_path(self) -> Path:
        assert self.archive is not None  # Set in __post_init__.
        return self.archive

    def is_prepared(self) -> bool:
        return self.output_dir.exists()

    def fetch(self) -> Path:
        """Download the source archive, or reuse a valid cached copy."""
        if self.source == "drive":
            if not self.archive_path.exists() and not self.drive_url:
                raise ValueError(
                    "No cached archive and no Google Drive link. Pass a Drive link "
                    f"or set the {DRIVE_URL_ENV} environment variable."
                )
            return download_drive_archive(self.drive_url or "", self.archive_path)
        return download_dataset(self.archive_path)

    def prepare(self) -> dict[str, int]:
        """Turn the fetched archive into a new, validated output folder."""
        self._check_output_paths()
        if self.source == "drive":
            return install_prepared_archive(
                self.archive_path, self.output_dir, self.drive_file_id
            )
        extract_archive(self.archive_path, self.extracted_dir)
        build_dataset(self.extracted_dir, self.output_dir)
        return self.validate()

    def validate(self) -> dict[str, int]:
        """Check the prepared folder's layout, metadata, and image files."""
        return validate_prepared_dataset(self.output_dir)

    @staticmethod
    def validate_path(dataset_dir: Path = DEFAULT_OUTPUT) -> dict[str, int]:
        """Validate a dataset path without selecting a preparation source."""
        return validate_prepared_dataset(dataset_dir)

    def create(self) -> dict[str, int]:
        """Fetch and prepare a new dataset without reusing an existing output."""
        self._check_output_paths()
        self.fetch()
        return self.prepare()

    def ensure(self) -> dict[str, int]:
        """Reuse a valid existing dataset; otherwise fetch and prepare it."""
        if self.is_prepared():
            LOGGER.info("Dataset already exists; validating instead of re-downloading.")
            return self.validate()
        return self.create()

    def _check_output_paths(self) -> None:
        output = self.output_dir
        require_new_output(output)
        if self.archive_path == output or output in self.archive_path.parents:
            raise ValueError("Dataset output must not contain the archive.")
        extracted = self.extracted_dir
        if self.source == "kaggle" and (
            extracted == output or extracted in output.parents or output in extracted.parents
        ):
            raise ValueError("Dataset output must not overlap the extraction folder.")
