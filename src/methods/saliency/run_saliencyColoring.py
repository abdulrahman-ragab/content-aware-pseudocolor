"""Run saliency pseudocolor inference for every image in prepared test.csv."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.methods.saliency.paths import DEFAULT_CHECKPOINT
from src.methods.saliency.core import get_transforms
from src.methods.saliency.runner import create_saliency_runner
from src.shared_preprocessing import read_grayscale


PREPARED = ROOT / "data" / "prepared"
TEST_CSV = PREPARED / "splits" / "test.csv"
OUTPUT = ROOT / "results" / "saliency" / "test"


def write_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def main() -> int:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test split not found: {TEST_CSV}")
    if not DEFAULT_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {DEFAULT_CHECKPOINT}")
    with TEST_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Test split is empty: {TEST_CSV}")
    runner = create_saliency_runner(DEFAULT_CHECKPOINT)
    transform = get_transforms()
    for folder in ("images", "jet_overlay", "arrays"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    try:
        for row in tqdm(rows, desc="Saliency test inference", unit="image"):
            source = (PREPARED / row["image_path"]).resolve()
            gray = read_grayscale(source)
            tensor = transform(Image.fromarray(gray)).unsqueeze(0).to(runner._device)
            result = runner.colorize(tensor, gray)
            stem = Path(row["Image Index"]).stem
            write_rgb(OUTPUT / "images" / f"{stem}.png", result.rgb)
            write_rgb(OUTPUT / "jet_overlay" / f"{stem}.png", result.images["jet_overlay"])
            np.save(OUTPUT / "arrays" / f"{stem}.npy", result.arrays["saliency"])
    finally:
        runner.close()
    print(f"Saved {len(rows)} test outputs under {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
