"""Saliency-driven coloring: pure NumPy/OpenCV functions, independent of the model.

`saliency` is a float map in [0, 1] with the grayscale image's height and width.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

if __package__ and "." in __package__:
    from ..baseline.baseline import colorize_viridis, prepare_viridis_input
else:
    from baseline.baseline import colorize_viridis, prepare_viridis_input


ACTIVATION_THRESHOLD = 0.15
OVERLAY_ALPHA = 0.65

GrayImage = NDArray[np.uint8]
RGBImage = NDArray[np.uint8]
SaliencyMap = NDArray[np.float32]


def saliency_weight(saliency: SaliencyMap) -> SaliencyMap:
    """Per-pixel weight: 0 at or below the threshold, rising linearly to 1 at full saliency."""
    weight = (saliency - ACTIVATION_THRESHOLD) / (1.0 - ACTIVATION_THRESHOLD)
    return np.clip(weight, 0.0, 1.0).astype(np.float32)


def saliency_pseudocolor(grayscale: GrayImage, saliency: SaliencyMap) -> RGBImage:
    """Blend grayscale toward the fixed Viridis color of each pixel's own intensity.

    Non-salient pixels stay gray; fully salient pixels get the baseline Viridis
    color, so color marks where the model looked while intensity order is kept.
    """
    gray = prepare_viridis_input(grayscale)
    _check_saliency(gray, saliency)
    weight = saliency_weight(saliency)[:, :, None]
    return _blend(gray, colorize_viridis(gray), weight)


def jet_overlay(grayscale: GrayImage, saliency: SaliencyMap) -> RGBImage:
    """Grad-CAM heatmap (Jet colormap of saliency) over grayscale, faded below the threshold."""
    gray = prepare_viridis_input(grayscale)
    _check_saliency(gray, saliency)
    levels = np.rint(np.clip(saliency, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap = cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = saliency_weight(saliency)[:, :, None] * OVERLAY_ALPHA
    return _blend(gray, heatmap, alpha)


def render_saliency_comparison(
    grayscale: GrayImage, jet: RGBImage, pseudocolor: RGBImage, caption: str
) -> RGBImage:
    """Unscaled three-panel RGB view: original, Jet overlay, saliency-driven pseudocolor."""
    height, width = grayscale.shape
    canvas = np.full((height + 70, width * 3, 3), 255, dtype=np.uint8)
    for index, panel in enumerate((np.repeat(grayscale[:, :, None], 3, axis=2), jet, pseudocolor)):
        canvas[40 : height + 40, index * width : (index + 1) * width] = panel
    for text, position in [
        ("Original grayscale", (8, 25)),
        ("Grad-CAM Jet overlay", (width + 8, 25)),
        ("Saliency-driven pseudocolor", (2 * width + 8, 25)),
        (caption, (8, height + 60)),
    ]:
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return canvas


def _blend(gray: GrayImage, color: RGBImage, weight: NDArray[np.float32]) -> RGBImage:
    base = gray[:, :, None].astype(np.float32)
    blended = base + weight * (color.astype(np.float32) - base)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _check_saliency(gray: GrayImage, saliency: SaliencyMap) -> None:
    if saliency.shape != gray.shape:
        raise ValueError(
            f"Saliency shape {saliency.shape} does not match image shape {gray.shape}."
        )
    if not np.all(np.isfinite(saliency)):
        raise ValueError("Saliency map contains non-finite values.")
