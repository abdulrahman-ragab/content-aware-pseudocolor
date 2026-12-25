"""Fixed Viridis pseudocolor method for native-resolution 8-bit grayscale images.

Pure image functions only: file discovery, decoding, writing, and run orchestration
belong to the application (`src/application.py`, `src/shared_preprocessing`).
"""

import cv2
import numpy as np
import csv
import logging
from pathlib import Path
from numpy.typing import NDArray
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREPARED_DIR = PROJECT_ROOT / "data" / "prepared"
TEST_CSV = PREPARED_DIR / "splits" / "test.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "baseline" / "test"

if __package__:
    from ...shared_preprocessing import read_grayscale
else:
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.shared_preprocessing import read_grayscale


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


def main() -> int:
    """Color each image listed in the prepared test split and save RGB PNGs."""
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test split not found: {TEST_CSV}. Run preprocessing first.")
    with TEST_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Test split is empty: {TEST_CSV}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for row in tqdm(rows, desc="Baseline Viridis", unit="image"):
        relative = row.get("image_path") or Path("one_per_patient/images") / row["Image Index"]
        source = (PREPARED_DIR / relative).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Image from test split not found: {source}")
        gray = read_grayscale(source)
        rgb = apply_viridis(gray)
        destination = OUTPUT_DIR / row["Image Index"]
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError(f"Could not encode output image: {destination}")
        destination.write_bytes(encoded.tobytes())
    print(f"Viridis test outputs: {len(rows)} images -> {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
