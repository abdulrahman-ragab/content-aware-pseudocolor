"""Discover inputs and decode native-resolution grayscale without changing intensities."""

import logging
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


LOGGER = logging.getLogger(__name__)


def discover_pngs(input_path: Path) -> list[Path]:
    """Return one PNG or recursively sorted PNG files; reject missing or empty inputs."""
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() != ".png":
            raise ValueError(f"Expected a PNG image: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input image or directory does not exist: {input_path}")
    paths = sorted(
        (p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.relative_to(input_path).as_posix(),
    )
    if not paths:
        raise ValueError(f"No PNG images found under {input_path}")
    return paths


def read_grayscale(path: Path) -> NDArray[np.uint8]:
    """Read grayscale pixels, including lossless opaque RGB/RGBA representations."""
    # Byte-based decoding also supports Windows paths containing non-ASCII characters.
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"Image file is empty: {path}")
    grayscale = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if grayscale is None:
        raise ValueError(f"Cannot decode image: {path}")
    if grayscale.dtype != np.uint8:
        raise ValueError(
            f"Expected an 8-bit grayscale image: {path} "
            f"(dtype={grayscale.dtype}, shape={grayscale.shape})."
        )
    if grayscale.ndim == 3 and grayscale.shape[2] in (3, 4):
        if not (
            np.array_equal(grayscale[:, :, 0], grayscale[:, :, 1])
            and np.array_equal(grayscale[:, :, 0], grayscale[:, :, 2])
        ):
            raise ValueError(f"Expected grayscale pixels with identical RGB channels: {path}")
        if grayscale.shape[2] == 4 and not np.all(grayscale[:, :, 3] == 255):
            raise ValueError(f"Expected fully opaque grayscale pixels; found transparency: {path}")
        LOGGER.info(
            "Reading %s as grayscale: identical RGB channels%s; intensities unchanged.",
            path.name,
            " and fully opaque alpha" if grayscale.shape[2] == 4 else "",
        )
        return grayscale[:, :, 0].copy()
    if grayscale.ndim != 2:
        raise ValueError(
            f"Expected an 8-bit grayscale image: {path} "
            f"(dtype={grayscale.dtype}, shape={grayscale.shape})."
        )
    return grayscale
