"""Compare Grad-CAM colored regions with NIH box annotations on test images."""

from pathlib import Path
import csv
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
TEST_CSV = PREPARED / "splits" / "test.csv"
BBOX_CSV = PREPARED / "bounding_box_images" / "metadata" / "BBox_List_2017.csv"
JET_DIR = ROOT / "results" / "saliency" / "test" / "jet_overlay"
MAP_DIR = ROOT / "results" / "saliency" / "test" / "arrays"
OUT = ROOT / "results" / "evaluation" / "roi_localization"
THRESHOLD = 0.15
SAMPLE_COUNT = 12


def read_boxes(path: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    boxes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if not row or row[0] == "Image Index":
                continue
            if len(row) < 6:
                raise ValueError(f"Expected image, label, x, y, w, h in row: {row}")
            boxes.setdefault(row[0], []).append(tuple(map(float, row[2:6])))
    return boxes


def main() -> int:
    for path in (TEST_CSV, BBOX_CSV):
        if not path.is_file():
            raise FileNotFoundError(path)
    boxes = read_boxes(BBOX_CSV)
    test = pd.read_csv(TEST_CSV)
    selected = test[test["Image Index"].isin(boxes)].copy()
    if selected.empty:
        raise RuntimeError("No box-annotated images are present in test.csv; regenerate test split.")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    for _, row in tqdm(selected.iterrows(), total=len(selected), desc="ROI localization", unit="image"):
        name = str(row["Image Index"])
        image_path = PREPARED / str(row["image_path"])
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        jet = cv2.imread(str(JET_DIR / name), cv2.IMREAD_COLOR)
        salpath = MAP_DIR / (Path(name).stem + ".npy")
        if gray is None or jet is None or not salpath.is_file():
            raise FileNotFoundError(f"Missing source/overlay/map for {name}")
        sal = np.load(salpath)
        pred = sal >= THRESHOLD
        gt = np.zeros(gray.shape, dtype=bool)
        for x, y, w, h in boxes[name]:
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(gray.shape[1], int(round(x + w))), min(gray.shape[0], int(round(y + h)))
            gt[y0:y1, x0:x1] = True
        inter = int(np.logical_and(pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())
        precision = inter / int(pred.sum()) if pred.any() else 0.0
        recall = inter / int(gt.sum()) if gt.any() else 0.0
        ys, xs = np.where(pred)
        gy, gx = np.where(gt)
        error = float(np.hypot(xs.mean() - gx.mean(), ys.mean() - gy.mean())) if len(xs) and len(gx) else float("nan")
        rows.append({"image": name, "iou": inter / union if union else 0.0, "precision": precision, "recall": recall, "localization_error_px": error, "threshold": THRESHOLD})
        if len(samples) < SAMPLE_COUNT:
            vis = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
            overlay = vis.copy()
            overlay[gt] = (0.65 * overlay[gt] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
            overlay[pred] = (0.65 * overlay[pred] + 0.35 * np.array([255, 0, 0])).astype(np.uint8)
            samples.append((name, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), vis, overlay))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_image_metrics.csv", index=False)
    df[["iou", "precision", "recall", "localization_error_px"]].mean().to_frame("mean").to_csv(OUT / "summary_metrics.csv")
    cols = 3
    fig, axes = plt.subplots(len(samples), cols, figsize=(15, 4 * len(samples)), squeeze=False)
    for i, (name, original, jet, overlap) in enumerate(samples):
        for j, (im, title) in enumerate(((original, "Original"), (jet, "Grad-CAM Jet overlay"), (overlap, "GT green / predicted red"))):
            axes[i, j].imshow(im); axes[i, j].set_title(f"{name} — {title}"); axes[i, j].axis("off")
    fig.tight_layout(); fig.savefig(OUT / "roi_comparison_samples.png", dpi=150); plt.close(fig)
    print(f"Evaluated {len(rows)} box test images. Results: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
