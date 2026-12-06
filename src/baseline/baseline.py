"""Fixed Viridis pseudocolor method for native-resolution 8-bit grayscale images.

Pure image functions only: file discovery, decoding, writing, and run orchestration
belong to the application (`src/application.py`, `src/shared_preprocessing`).
"""

import cv2
import numpy as np
from numpy.typing import NDArray


def prepare_viridis_input(grayscale: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Viridis-specific preprocessing: validate only; intensities and size stay unchanged."""
    if grayscale.dtype != np.uint8:
        raise ValueError(f"Expected uint8 pixels, got {grayscale.dtype}.")
    if grayscale.ndim != 2 or grayscale.size == 0:
        raise ValueError("Expected a non-empty, two-dimensional grayscale image.")
    return np.ascontiguousarray(grayscale)


def colorize_viridis(prepared: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Map an output of `prepare_viridis_input` to RGB with OpenCV's fixed Viridis LUT."""
    bgr = cv2.applyColorMap(prepared, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def apply_viridis(grayscale: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Validate, then map unchanged grayscale intensities to RGB Viridis."""
    return colorize_viridis(prepare_viridis_input(grayscale))


_LEGEND = apply_viridis(np.arange(256, dtype=np.uint8).reshape(1, 256))
_LEGEND.flags.writeable = False


def render_comparison(
    grayscale: NDArray[np.uint8], rgb: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    """Return an unscaled RGB side-by-side panel with a fixed 0-255 Viridis colorbar."""
    height, width = grayscale.shape
    panel_width = max(width, 256)
    canvas = np.full((height + 100, panel_width * 2, 3), 255, dtype=np.uint8)
    canvas[40 : height + 40, :width] = grayscale[:, :, None]
    canvas[40 : height + 40, panel_width : panel_width + width] = rgb
    canvas[height + 50 : height + 70, panel_width : panel_width + 256] = _LEGEND
    for text, position in [
        ("Original grayscale", (8, 25)),
        ("Fixed Viridis", (panel_width + 8, 25)),
        ("Intensity: 0", (panel_width, height + 90)),
        ("255", (panel_width + 220, height + 90)),
    ]:
        cv2.putText(
            canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )
    return canvas