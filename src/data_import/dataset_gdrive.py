"""Download a prepared my_dataset.zip shared on Google Drive and install it."""

import argparse
import csv
import hashlib
import json
import logging
import re
import shutil
import sys
import tempfile
import zlib
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Sequence
from urllib.parse import parse_qs, urlparse
from zipfile import BadZipFile, ZipFile

import requests
from tqdm import tqdm

from ._paths import DEFAULT_DRIVE_ARCHIVE, DEFAULT_OUTPUT, PROJECT_ROOT, require_new_output
from .dataset_extract import extract_archive
from .dataset_validate import REQUIRED_FILES, validate_prepared_dataset


LOGGER = logging.getLogger(__name__)
DRIVE_DOWNLOAD_URL = "https://drive.usercontent.google.com/download"
ACQUISITION_FILE = "acquisition.json"
CHUNK_SIZE = 1024 * 1024
TIMEOUT_SECONDS = 60
_FILE_ID = re.compile(r"^[A-Za-z0-9_-]{10,}$")


def parse_drive_file_id(link_or_id: str) -> str:
    """Accept a Drive share link (…/file/d/<id>/…, ?id=<id>) or a bare file ID."""
    value = link_or_id.strip()
    if _FILE_ID.match(value):
        return value
    parsed = urlparse(value)
    if parsed.scheme in ("http", "https") and (parsed.hostname or "").endswith("google.com"):
        match = re.search(r"/d/([A-Za-z0-9_-]{10,})", parsed.path)
        if match:
            return match.group(1)
        ids = parse_qs(parsed.query).get("id", [])
        if ids and _FILE_ID.match(ids[0]):
            return ids[0]
    raise ValueError(f"Not a Google Drive file link or ID: {link_or_id!r}")


class _DownloadFormParser(HTMLParser):
    """Collect Drive's large-file 'download anyway' form and its hidden fields."""

    def __init__(self) -> None:
        super().__init__()
        self.action: str | None = None
        self.fields: dict[str, str] = {}
        self._in_form = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}
        if tag == "form" and self.action is None and "download" in values.get("action", ""):
            self.action = values["action"]
            self._in_form = True
        elif tag == "input" and self._in_form and values.get("name"):
            self.fields[values["name"]] = values.get("value", "")

    def handle_endtag(self, tag: str) -> None:
        if tag == "form":
            self._in_form = False


_NOT_DOWNLOADABLE = (
    "Google Drive did not return the file. Check that the file is shared as "
    "'Anyone with the link', the link/ID is correct, and the Drive download "
    "quota has not been exceeded (retry later if it has)."
)


def _is_html(response: requests.Response) -> bool:
    return "text/html" in response.headers.get("Content-Type", "").lower()


def _checked_get(session: requests.Session, url: str, params: dict[str, str]) -> requests.Response:
    response = session.get(url, params=params, stream=True, timeout=TIMEOUT_SECONDS)
    if response.status_code in (401, 403, 404):
        response.close()
        raise RuntimeError(f"HTTP {response.status_code}: {_NOT_DOWNLOADABLE}")
    response.raise_for_status()
    return response


def _open_drive_download(session: requests.Session, file_id: str) -> requests.Response:
    """Return a streaming response for the file, following Drive's confirmation page."""
    response = _checked_get(
        session, DRIVE_DOWNLOAD_URL, {"id": file_id, "export": "download"}
    )
    if not _is_html(response):
        return response

    form = _DownloadFormParser()
    form.feed(response.text)
    response.close()
    action = urlparse(form.action or "")
    if form.action and action.scheme == "https" and (action.hostname or "").endswith(".google.com"):
        response = _checked_get(session, form.action, form.fields)
        if not _is_html(response):
            return response
        response.close()
    raise RuntimeError(_NOT_DOWNLOADABLE)


def find_dataset_prefix(names: Sequence[str]) -> str:
    """Return the ZIP folder ('' or 'wrapper/') that holds the prepared dataset."""
    available = {name.rstrip("/") for name in names}
    prefixes = {""}
    for name in names:
        parts = PurePosixPath(name).parts
        if len(parts) > 1:
            prefixes.add(parts[0] + "/")
    matches = sorted(
        prefix for prefix in prefixes
        if all(prefix + required in available for required in REQUIRED_FILES)
    )
    if len(matches) != 1:
        raise ValueError(
            "ZIP is not a prepared my_dataset archive: expected exactly one folder "
            f"containing {', '.join(REQUIRED_FILES)} (found {len(matches)})."
        )
    return matches[0]


def _check_prepared_archive(path: Path) -> str:
    with ZipFile(path) as archive:
        return find_dataset_prefix(archive.namelist())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_drive_archive(link_or_id: str, archive_path: Path = DEFAULT_DRIVE_ARCHIVE) -> Path:
    """Download atomically; reuse an existing archive only if it is a prepared ZIP."""
    archive_path = archive_path.expanduser().resolve()
    if archive_path.exists():
        _check_prepared_archive(archive_path)
        LOGGER.info("Reusing existing archive: %s", archive_path)
        return archive_path

    file_id = parse_drive_file_id(link_or_id)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".drive-download-", dir=archive_path.parent
    ) as temporary:
        partial = Path(temporary) / archive_path.name
        LOGGER.info("Downloading Google Drive file %s", file_id)
        with requests.Session() as session:
            response = _open_drive_download(session, file_id)
            with response, partial.open("wb") as output, tqdm(
                total=int(response.headers.get("Content-Length", 0)) or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Downloading",
                file=sys.stderr,
            ) as progress:
                for chunk in response.iter_content(CHUNK_SIZE):
                    output.write(chunk)
                    progress.update(len(chunk))
        _check_prepared_archive(partial)
        if archive_path.exists():
            raise FileExistsError(f"Archive appeared during download: {archive_path}")
        partial.rename(archive_path)
    LOGGER.info("Downloaded archive: %s", archive_path)
    return archive_path


def install_prepared_archive(
    archive_path: Path, output_dir: Path = DEFAULT_OUTPUT, source: str | None = None
) -> dict[str, int]:
    """Extract into staging, validate, then publish output_dir by rename."""
    archive_path = archive_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    require_new_output(output_dir)
    if archive_path == output_dir or output_dir in archive_path.parents:
        raise ValueError("Dataset output must not contain the archive.")
    prefix = _check_prepared_archive(archive_path)
    with ZipFile(archive_path) as archive:
        expanded = sum(member.file_size for member in archive.infolist())
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output_dir.parent).free
    if expanded > free:
        raise OSError(
            f"Not enough disk space: archive expands to {expanded:,} bytes, "
            f"{free:,} bytes free under {output_dir.parent}."
        )

    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        extract_archive(archive_path, staging)
        dataset_root = staging / prefix if prefix else staging
        summary = validate_prepared_dataset(dataset_root)
        (dataset_root / ACQUISITION_FILE).write_text(
            json.dumps(
                {
                    "source": "google-drive",
                    "drive_file_id": source,
                    "archive": archive_path.name,
                    "archive_sha256": _sha256(archive_path),
                    "prepared_at": datetime.now(timezone.utc).isoformat(),
                    "summary": summary,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            raise FileExistsError(f"Output appeared during install: {output_dir}")
        dataset_root.rename(output_dir)
    LOGGER.info("Installed prepared dataset at %s: %s", output_dir, summary)
    return summary


def prepare_from_drive(
    link_or_id: str | None,
    archive_path: Path = DEFAULT_DRIVE_ARCHIVE,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, int]:
    """Download (or reuse) my_dataset.zip, then install and validate it."""
    output_dir = output_dir.expanduser().resolve()
    require_new_output(output_dir)
    # The manager imports Drive primitives; defer this import to avoid a cycle.
    from .dataset_manager import DatasetManager

    return DatasetManager(
        "drive", output_dir=output_dir, archive=archive_path, drive_url=link_or_id
    ).create()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-url", help="Drive share link or file ID.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_DRIVE_ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        prepare_from_drive(args.drive_url, args.archive, args.output_dir)
    except (
        OSError, ValueError, RuntimeError, BadZipFile, zlib.error, EOFError,
        csv.Error, requests.RequestException,
    ) as error:
        LOGGER.error("Google Drive dataset preparation failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
