"""Method contracts and lightweight method registry.

Method implementations are created only after the application has checked that
their runtime requirements are available, so heavy dependencies such as torch
are imported only when their method is selected.
"""

from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np
from numpy.typing import NDArray

if __package__:
    from .methods.baseline.baseline import (
        colorize_viridis,
        prepare_viridis_input,
        render_comparison,
    )
    from .methods.saliency.paths import DEFAULT_CHECKPOINT
else:
    from methods.baseline.baseline import (
        colorize_viridis,
        prepare_viridis_input,
        render_comparison,
    )
    from methods.saliency.paths import DEFAULT_CHECKPOINT


GrayImage = NDArray[np.uint8]
RGBImage = NDArray[np.uint8]


@dataclass(frozen=True)
class MethodOutput:
    """One method's primary RGB result plus optional named RGB images and data."""

    rgb: RGBImage
    images: Mapping[str, RGBImage] = field(default_factory=dict)
    arrays: Mapping[str, NDArray[Any]] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MethodOptions:
    """Run-level settings that some methods need to check availability or start."""

    saliency_checkpoint: Path = DEFAULT_CHECKPOINT


class MethodRunner(Protocol):
    """A run-scoped method; preprocessing must not mutate the shared original."""

    method_id: str
    parallel_safe: bool

    def settings(self) -> dict[str, Any]: ...

    def preprocess(self, original: GrayImage) -> Any: ...

    def colorize(self, prepared: Any, original: GrayImage) -> MethodOutput: ...

    def render_comparison(
        self, original: GrayImage, output: MethodOutput
    ) -> RGBImage: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class MethodSpec:
    """Lightweight method metadata and deferred runtime factory."""

    method_id: str
    check_available: Callable[[MethodOptions], str | None]
    create: Callable[[MethodOptions], MethodRunner]


class ViridisRunner:
    method_id = "viridis"
    parallel_safe = True

    def settings(self) -> dict[str, Any]:
        return {
            "lut": "OpenCV COLORMAP_VIRIDIS",
            "preprocessing": "none (validated native-resolution uint8 intensities)",
            "intensity_range": [0, 255],
        }

    def preprocess(self, original: GrayImage) -> GrayImage:
        return prepare_viridis_input(original)

    def colorize(self, prepared: GrayImage, original: GrayImage) -> MethodOutput:
        del original
        return MethodOutput(rgb=colorize_viridis(prepared))

    def render_comparison(
        self, original: GrayImage, output: MethodOutput
    ) -> RGBImage:
        return render_comparison(original, output.rgb)

    def close(self) -> None:
        pass


def _viridis_available(options: MethodOptions) -> str | None:
    del options
    return None


def _create_viridis(options: MethodOptions) -> MethodRunner:
    del options
    return ViridisRunner()


def _saliency_available(options: MethodOptions) -> str | None:
    missing = [name for name in ("torch", "torchvision", "PIL") if find_spec(name) is None]
    if missing:
        return (
            f"missing Python package(s) {', '.join(missing)}; "
            "install src/requirements-saliency.txt"
        )
    checkpoint = Path(options.saliency_checkpoint).expanduser()
    if not checkpoint.is_file():
        return (
            f"checkpoint not found: {checkpoint}; train with "
            "src/saliency/cnn_model.py or pass --checkpoint"
        )
    return None


def _create_saliency(options: MethodOptions) -> MethodRunner:
    if __package__:
        from .methods.saliency.runner import create_saliency_runner
    else:
        from methods.saliency.runner import create_saliency_runner
    return create_saliency_runner(options.saliency_checkpoint)


METHODS: dict[str, MethodSpec] = {
    "viridis": MethodSpec(
        method_id="viridis",
        check_available=_viridis_available,
        create=_create_viridis,
    ),
    "saliency": MethodSpec(
        method_id="saliency",
        check_available=_saliency_available,
        create=_create_saliency,
    ),
}
