"""Safely extract a dataset ZIP with a resumable byte-level progress bar."""

import argparse
import logging
import os
import stat
import sys
import tempfile
import zlib
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Sequence
from zipfile import BadZipFile, ZipFile, ZipInfo

from tqdm import tqdm


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "dataset" / "nih_chest_xray" / "data.zip"
DEFAULT_EXTRACTED = DEFAULT_ARCHIVE.parent / "extracted"
CHUNK_SIZE = 1024 * 1024


def _safe_destination(destination: Path, member: ZipInfo) -> Path:
    """Resolve a ZIP member below destination; reject traversal and symlinks."""
    member_path = PurePosixPath(member.filename)
    if (
        member_path.is_absolute()
        or "\\" in member.filename
        or ":" in member.filename
        or "\x00" in member.filename
        or any(
            part in ("", ".", "..") for part in member_path.parts
        )
        or not member_path.parts
    ):
        raise ValueError(f"Unsafe ZIP member path: {member.filename!r}")

    mode = member.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ValueError(f"ZIP symlink members are not supported: {member.filename!r}")

    target = destination.joinpath(*member_path.parts).resolve()
    try:
        target.relative_to(destination.resolve())
    except ValueError as error:
        raise ValueError(
            f"ZIP member escapes output directory: {member.filename!r}"
        ) from error
    return target


def _copy_member(
    source: BinaryIO, target: Path, member: ZipInfo, progress: tqdm
) -> None:
    """Write one member atomically; ZipExtFile validates CRC when fully read."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".part", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            copied = 0
            while True:
                chunk = source.read(CHUNK_SIZE)
                if not chunk:
                    break
                output.write(chunk)
                copied += len(chunk)
                progress.update(len(chunk))
        if copied != member.file_size:
            raise OSError(
                f"Extracted size mismatch for {member.filename}: "
                f"expected {member.file_size}, wrote {copied}."
            )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _matches_member(path: Path, member: ZipInfo) -> bool:
    """Verify an existing file's size and CRC so interrupted runs can resume."""
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open("rb") as extracted:
        while True:
            chunk = extracted.read(CHUNK_SIZE)
            if not chunk:
                break
            checksum = zlib.crc32(chunk, checksum)
    if checksum & 0xFFFFFFFF != member.CRC:
        return False
    return True


def extract_archive(
    archive_path: Path = DEFAULT_ARCHIVE, output_dir: Path = DEFAULT_EXTRACTED
) -> int:
    """Extract files with path checks, CRC verification, resume support and progress."""
    archive_path = archive_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")
    if archive_path == output_dir or archive_path in output_dir.parents:
        raise ValueError("Output directory must not contain or replace the ZIP archive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    with ZipFile(archive_path) as archive:
        members = archive.infolist()
        files = [member for member in members if not member.is_dir()]
        total_bytes = sum(member.file_size for member in files)
        with tqdm(
            total=total_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Extracting",
            file=sys.stderr,
        ) as progress:
            for member in members:
                target = _safe_destination(output_dir, member)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if target.exists() and _matches_member(target, member):
                    progress.update(member.file_size)
                    extracted_count += 1
                    continue
                with archive.open(member, "r") as source:
                    _copy_member(source, target, member, progress)
                extracted_count += 1
    LOGGER.info(
        "Extracted and verified %d files into %s", extracted_count, output_dir
    )
    return extracted_count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Path to the downloaded dataset ZIP.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EXTRACTED,
        help="Directory to extract into; existing valid files are verified and reused.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        extract_archive(args.archive, args.output_dir)
    except (
        OSError,
        ValueError,
        BadZipFile,
        zlib.error,
        EOFError,
        RuntimeError,
        NotImplementedError,
    ) as error:
        LOGGER.error("Extraction failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
