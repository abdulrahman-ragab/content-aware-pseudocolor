"""Run selected pseudocolor methods over local PNG images.

Every image is decoded once by the shared preprocessing. Each method then applies
its own preprocessing before coloring, so method-specific transforms (for example
a future model's resize and normalization) never alter another method's input.
Images are processed by a bounded thread pool: OpenCV releases the GIL while
decoding and encoding PNGs, which dominate the run time.
"""

import json
import logging
import os
import platform
import tempfile
import time
from _thread import LockType
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

import cv2
import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

if __package__:
    from .method_registry import METHODS, MethodOptions, MethodOutput, MethodRunner, MethodSpec
    from .shared_preprocessing import discover_pngs, read_grayscale
else:
    from method_registry import METHODS, MethodOptions, MethodOutput, MethodRunner, MethodSpec
    from shared_preprocessing import discover_pngs, read_grayscale


LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = 3
RUN_ERRORS = (OSError, ValueError, RuntimeError, cv2.error)
DEFAULT_WORKERS = min(8, os.cpu_count() or 1)
RESERVED_OUTPUT_NAMES = frozenset({"images", "arrays", "comparisons"})
GrayImage = NDArray[np.uint8]
RGBImage = NDArray[np.uint8]


@dataclass(frozen=True)
class RunRequest:
    input_path: Path
    output_dir: Path
    methods: tuple[str, ...] = ("viridis",)
    gallery_size: int = 10
    workers: int = DEFAULT_WORKERS
    options: MethodOptions = MethodOptions()


@dataclass(frozen=True)
class RunSummary:
    manifest_path: Path
    image_count: int
    elapsed_seconds: float


def save_rgb(path: Path, rgb: RGBImage) -> None:
    """Encode RGB pixels as a lossless PNG, reporting encoding or filesystem errors."""
    success, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise OSError(f"Could not encode PNG: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def run_application(request: RunRequest) -> RunSummary:
    """Process a PNG or a folder; publish the manifest only after every output succeeds."""
    specs = _select_methods(request.methods)
    if request.gallery_size < 0:
        raise ValueError("Gallery size must be non-negative.")
    if request.workers < 1:
        raise ValueError("Workers must be at least 1.")
    input_path = Path(request.input_path).expanduser().resolve()
    output_dir = Path(request.output_dir).expanduser().resolve()
    input_root = input_path if input_path.is_dir() else input_path.parent
    _check_output_dir(input_root, output_dir)
    paths = discover_pngs(input_path)

    unavailable = {
        spec.method_id: reason
        for spec in specs
        if (reason := spec.check_available(request.options)) is not None
    }
    if unavailable:
        reasons = "; ".join(
            f"{method_id}: {reason}" for method_id, reason in unavailable.items()
        )
        raise ValueError(f"Unavailable method(s): {reasons}")

    with ExitStack() as stack:
        runners: list[_RunnerState] = []
        for spec in specs:
            runner = spec.create(request.options)
            stack.callback(runner.close)
            if runner.method_id != spec.method_id:
                raise ValueError(
                    f"Method factory for {spec.method_id} created {runner.method_id}."
                )
            runners.append(_RunnerState(runner, Lock()))

        method_settings = {
            state.runner.method_id: state.runner.settings()
            for state in runners
        }
        _ensure_json_compatible(method_settings, "Method settings")
        workers = request.workers
        output_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        records: list[dict[str, Any]] = [{} for _ in paths]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _process_image, source, source.relative_to(input_root),
                    output_dir, runners, index < request.gallery_size,
                ): index
                for index, source in enumerate(paths)
            }
            try:
                for future in tqdm(
                    as_completed(futures), total=len(futures),
                    desc="Processing images", unit="image",
                ):
                    records[futures[future]] = future.result()
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        elapsed = time.perf_counter() - started

        stack.close()
        manifest_path = output_dir / "manifest.json"
        _write_json_atomically(manifest_path, {
            "schema_version": SCHEMA_VERSION,
            "input": str(input_path),
            "methods": method_settings,
            "shared_preprocessing": (
                "recursive sorted PNG discovery; native grayscale or identical RGB "
                "channels with fully opaque alpha; no resizing or intensity changes"
            ),
            "output_color_order": "RGB",
            "output_format": "PNG",
            "library_versions": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
            },
            "image_count": len(records),
            "gallery_size": min(request.gallery_size, len(records)),
            "workers": workers,
            "elapsed_seconds": round(elapsed, 3),
            "images": records,
        })
        LOGGER.info(
            "Processed %d images in %.1f s with %d worker(s); manifest: %s",
            len(records), elapsed, workers, manifest_path,
        )
        return RunSummary(manifest_path, len(records), elapsed)


def _process_image(
    source: Path,
    relative: Path,
    output_dir: Path,
    methods: list["_RunnerState"],
    with_comparison: bool,
) -> dict[str, Any]:
    original = read_grayscale(source)
    record: dict[str, Any] = {
        "source": relative.as_posix(),
        "height": original.shape[0],
        "width": original.shape[1],
        "methods": {},
    }
    for state in methods:
        method = state.runner
        if method.parallel_safe:
            output = method.colorize(method.preprocess(original), original)
        else:
            with state.lock:
                output = method.colorize(method.preprocess(original), original)
        _check_result(output.rgb, original, method.method_id, relative)
        for name, image in output.images.items():
            _check_output_name(name)
            if name in RESERVED_OUTPUT_NAMES:
                raise ValueError(f"Reserved image name from {method.method_id}: {name}")
            _check_result(image, original, f"{method.method_id} {name}", relative)
        details = dict(output.details)
        _ensure_json_compatible(details, f"{method.method_id} details")
        destination = Path(method.method_id) / "images" / relative
        save_rgb(output_dir / destination, output.rgb)
        method_record: dict[str, Any] = {
            "image": destination.as_posix(),
            "extra_images": {},
            "comparison": None,
            "arrays": None,
            "details": details,
        }
        for name, image in output.images.items():
            extra = Path(method.method_id) / name / relative
            save_rgb(output_dir / extra, image)
            method_record["extra_images"][name] = extra.as_posix()
        if output.arrays:
            array_name = relative.with_name(relative.name + ".npz")
            arrays_path = Path(method.method_id) / "arrays" / array_name
            save_arrays(output_dir / arrays_path, output.arrays)
            method_record["arrays"] = arrays_path.as_posix()
        if with_comparison:
            comparison = Path(method.method_id) / "comparisons" / relative
            save_rgb(
                output_dir / comparison,
                method.render_comparison(original, output),
            )
            method_record["comparison"] = comparison.as_posix()
        record["methods"][method.method_id] = method_record
    return record


def save_arrays(path: Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    """Save named numeric arrays losslessly as one NPZ file."""
    if not arrays:
        return
    for name, array in arrays.items():
        _check_output_name(name)
        try:
            has_object_dtype = np.asarray(array).dtype.hasobject
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid array value: {name}") from error
        if has_object_dtype:
            raise ValueError(f"Object arrays are not supported: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


@dataclass
class _RunnerState:
    runner: MethodRunner
    lock: LockType


def _check_output_name(name: Any) -> None:
    """Names become file or folder names, so allow only ASCII letters, digits and '_'."""
    if (
        not isinstance(name, str)
        or not name
        or not name.isascii()
        or not name.replace("_", "").isalnum()
    ):
        raise ValueError(f"Invalid output name: {name!r}")


def _select_methods(method_ids: tuple[str, ...]) -> list[MethodSpec]:
    if not method_ids:
        raise ValueError("Select at least one method.")
    unknown = [method_id for method_id in method_ids if method_id not in METHODS]
    if unknown:
        raise ValueError(
            f"Unavailable method(s): {', '.join(unknown)}. "
            f"Available: {', '.join(sorted(METHODS))}."
        )
    return [METHODS[method_id] for method_id in dict.fromkeys(method_ids)]


def _check_output_dir(input_root: Path, output_dir: Path) -> None:
    if (
        input_root == output_dir
        or input_root in output_dir.parents
        or output_dir in input_root.parents
    ):
        raise ValueError("Input and output directories must not overlap.")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Output directory must be empty or new: {output_dir}")


def _check_result(
    rgb: RGBImage, original: GrayImage, method_id: str, relative: Path
) -> None:
    if rgb.dtype != np.uint8 or rgb.shape != (*original.shape, 3):
        raise ValueError(
            f"{method_id} returned {rgb.dtype} {rgb.shape} for {relative}; "
            f"expected uint8 {(*original.shape, 3)}."
        )


def _write_json_atomically(path: Path, content: dict[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=".manifest-",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(content, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                LOGGER.exception("Could not remove temporary manifest: %s", temporary)
        raise


def _ensure_json_compatible(value: Any, description: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must contain finite JSON-compatible values.") from error
