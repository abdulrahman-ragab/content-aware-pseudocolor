# Intrinsic pseudo-color mapping evaluation


from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from scipy.stats import spearmanr
from skimage.color import rgb2lab, deltaE_ciede2000


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

# These paths are relative to this script's location.
BASE_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = BASE_DIR.parents[1]
PREPARED_DIR = PROJECT_ROOT / "data" / "prepared"
TEST_CSV = PREPARED_DIR / "splits" / "test.csv"
VIRIDIS_DIR = PROJECT_ROOT / "results" / "baseline" / "test"
SALIENCY_DIR = PROJECT_ROOT / "results" / "saliency" / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "intrinsic"


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Intensity grouping:
# 5 means intensities 0-4, 5-9, ..., 250-255 are grouped.
BIN_WIDTH = 5

# Discriminability compares colors whose original intensities differ
# by approximately this amount. Must be a multiple of BIN_WIDTH.
DISCRIMINABILITY_INTENSITY_STEP = 10

# Approximate just-noticeable-difference reference for CIEDE2000.
# Treat this as a configurable reference, not a universal medical threshold.
DELTA_E_THRESHOLD = 2.3

# Exclude near-black pixels if they are mostly outside-image background.
# Set to 0 to include every pixel.
MIN_VALID_INTENSITY = 5

# Minimum number of pixels required in an intensity bin.
MIN_PIXELS_PER_BIN = 20


# ---------------------------------------------------------------------
# 2. IMAGE LOADING AND MATCHING
# ---------------------------------------------------------------------

def read_grayscale(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def read_color_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_index(folder, suffix):
    """
    Returns {common_image_id: filepath}.
    Example:
      00000012_000_gradcam.png -> 00000012_000
    """
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")

    indexed = {}

    for path in folder.iterdir():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if not path.stem.endswith(suffix):
            continue

        image_id = path.stem[:-len(suffix)]

        if image_id in indexed:
            raise ValueError(
                f"Duplicate image ID '{image_id}' in {folder}: "
                f"{indexed[image_id].name} and {path.name}"
            )

        indexed[image_id] = path

    return indexed


def match_image_files():
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test split not found: {TEST_CSV}")
    originals = {}
    for row in pd.read_csv(TEST_CSV).to_dict("records"):
        image_id = Path(str(row["Image Index"])).stem
        originals[image_id] = PREPARED_DIR / str(row["image_path"])
    viridis_files = {path.stem: path for path in VIRIDIS_DIR.glob("*.png")}
    saliency_files = {path.stem: path for path in SALIENCY_DIR.glob("*.png")}
    original_files = originals

    common_ids = sorted(
        set(original_files) & set(viridis_files) & set(saliency_files)
    )

    print(f"Original images found: {len(original_files)}")
    print(f"Viridis images found:  {len(viridis_files)}")
    print(f"Saliency images found: {len(saliency_files)}")
    print(f"Complete matched triplets: {len(common_ids)}")

    missing = (
        (set(original_files) | set(viridis_files) | set(saliency_files))
        - set(common_ids)
    )
    if missing:
        print(f"WARNING: {len(missing)} image IDs do not have all three versions.")
        print("First missing IDs:", sorted(missing)[:10])

    if not common_ids:
        raise RuntimeError(
            "No complete image triplets found. Check folder paths and filename suffixes."
        )

    return [
        (
            image_id,
            original_files[image_id],
            viridis_files[image_id],
            saliency_files[image_id],
        )
        for image_id in common_ids
    ]


# ---------------------------------------------------------------------
# 3. BUILD AN INTENSITY-CONDITIONED COLOR PROFILE
# ---------------------------------------------------------------------

def build_intensity_profile(gray, rgb):
    """
    Associates each original grayscale intensity with the mean Lab color
    of output pixels having that intensity.

    This is important:
      - For a fixed LUT, the profile approximates the LUT itself.
      - For a spatially varying saliency output, it is an image-level
        conditional average. It can mix different locations/saliency values.

    Returns:
      centers: intensity-bin centers
      mean_lab: mean Lab color for each sufficiently populated bin
      mean_luminance: mean L* for each sufficiently populated bin
      counts: number of pixels in each bin
    """
    if gray.shape[:2] != rgb.shape[:2]:
        raise ValueError(
            f"Image dimensions do not match: original={gray.shape}, output={rgb.shape}"
        )

    lab = rgb2lab(rgb.astype(np.float32) / 255.0)

    gray_flat = gray.astype(np.uint8).ravel()
    lab_flat = lab.reshape(-1, 3)

    valid = gray_flat >= MIN_VALID_INTENSITY
    gray_flat = gray_flat[valid]
    lab_flat = lab_flat[valid]

    number_of_bins = int(np.ceil(256 / BIN_WIDTH))
    bin_ids = np.minimum(gray_flat // BIN_WIDTH, number_of_bins - 1)

    counts = np.bincount(bin_ids, minlength=number_of_bins)

    sums = np.zeros((number_of_bins, 3), dtype=np.float64)
    for channel in range(3):
        sums[:, channel] = np.bincount(
            bin_ids,
            weights=lab_flat[:, channel],
            minlength=number_of_bins,
        )

    mean_lab = np.full((number_of_bins, 3), np.nan, dtype=np.float64)
    populated = counts >= MIN_PIXELS_PER_BIN
    mean_lab[populated] = sums[populated] / counts[populated, None]

    centers = np.arange(number_of_bins) * BIN_WIDTH + (BIN_WIDTH - 1) / 2
    centers = np.minimum(centers, 255)

    return centers, mean_lab, counts


# ---------------------------------------------------------------------
# 4. METRIC CALCULATIONS
# ---------------------------------------------------------------------

def calculate_metrics(gray, rgb):
    centers, mean_lab, counts = build_intensity_profile(gray, rgb)

    valid_bins = np.all(np.isfinite(mean_lab), axis=1)
    valid_indices = np.where(valid_bins)[0]

    if len(valid_indices) < 4:
        raise ValueError(
            "Too few populated intensity bins. Consider reducing BIN_WIDTH "
            "or MIN_PIXELS_PER_BIN."
        )

    # CIEDE2000 differences between consecutive populated bins.
    # Only truly adjacent bins are used; gaps are not bridged.
    adjacent_deltas = []
    adjacent_pairs = []

    for idx in range(len(mean_lab) - 1):
        if valid_bins[idx] and valid_bins[idx + 1]:
            delta = float(
                deltaE_ciede2000(
                    mean_lab[idx][None, :],
                    mean_lab[idx + 1][None, :],
                )[0]
            )
            adjacent_deltas.append(delta)
            adjacent_pairs.append((idx, idx + 1))

    adjacent_deltas = np.asarray(adjacent_deltas, dtype=float)

    if len(adjacent_deltas) == 0:
        raise ValueError("No adjacent populated intensity bins.")

    # A. Perceptual uniformity: coefficient of variation of adjacent Delta E.
    mean_adjacent_delta = float(np.mean(adjacent_deltas))
    std_adjacent_delta = float(np.std(adjacent_deltas, ddof=0))

    uniformity_cv = (
        std_adjacent_delta / mean_adjacent_delta
        if mean_adjacent_delta > 1e-12
        else np.nan
    )

    # B. Discriminability: Delta E between bins separated by the configured
    # grayscale intensity interval.
    bin_step = round(DISCRIMINABILITY_INTENSITY_STEP / BIN_WIDTH)

    if bin_step < 1:
        raise ValueError("Discriminability intensity step must be >= BIN_WIDTH.")

    discriminability_deltas = []

    for idx in range(len(mean_lab) - bin_step):
        other = idx + bin_step
        if valid_bins[idx] and valid_bins[other]:
            delta = float(
                deltaE_ciede2000(
                    mean_lab[idx][None, :],
                    mean_lab[other][None, :],
                )[0]
            )
            discriminability_deltas.append(delta)

    discriminability_deltas = np.asarray(discriminability_deltas, dtype=float)

    if len(discriminability_deltas):
        discriminability_mean = float(np.mean(discriminability_deltas))
        discriminability_median = float(np.median(discriminability_deltas))
        distinguishable_percent = float(
            100 * np.mean(discriminability_deltas >= DELTA_E_THRESHOLD)
        )
    else:
        discriminability_mean = np.nan
        discriminability_median = np.nan
        distinguishable_percent = np.nan

    # C. Luminance ordering: Spearman correlation between intensity-bin
    # centers and mean output L*. Weighting is not used: each populated
    # intensity bin contributes one point to the curve.
    mean_luminance = mean_lab[valid_bins, 0]
    intensity_values = centers[valid_bins]

    if np.unique(mean_luminance).size > 1:
        luminance_rho = float(
            spearmanr(intensity_values, mean_luminance).statistic
        )
    else:
        luminance_rho = np.nan

    # Also report the percentage of adjacent populated bins whose mean
    # lightness increases. This is easier to interpret than correlation alone.
    lightness_steps = []
    for idx in range(len(mean_lab) - 1):
        if valid_bins[idx] and valid_bins[idx + 1]:
            lightness_steps.append(
                mean_lab[idx + 1, 0] - mean_lab[idx, 0]
            )

    lightness_steps = np.asarray(lightness_steps, dtype=float)
    increasing_lightness_percent = (
        float(100 * np.mean(lightness_steps >= 0))
        if len(lightness_steps)
        else np.nan
    )

    # D. Color smoothness: abruptness in the sequence of adjacent Delta E.
    # Lower mean/max absolute change means fewer abrupt changes in transition rate.
    if len(adjacent_deltas) >= 2:
        delta_changes = np.abs(np.diff(adjacent_deltas))
        smoothness_mean_jump = float(np.mean(delta_changes))
        smoothness_max_jump = float(np.max(delta_changes))
    else:
        smoothness_mean_jump = np.nan
        smoothness_max_jump = np.nan

    return {
        "uniformity_CV": uniformity_cv,
        "adjacent_DeltaE_mean": mean_adjacent_delta,
        "adjacent_DeltaE_std": std_adjacent_delta,
        "discriminability_DeltaE_mean": discriminability_mean,
        "discriminability_DeltaE_median": discriminability_median,
        "discriminability_above_threshold_percent": distinguishable_percent,
        "luminance_spearman_rho": luminance_rho,
        "increasing_lightness_steps_percent": increasing_lightness_percent,
        "smoothness_mean_DeltaE": smoothness_mean_jump,
        "smoothness_max_DeltaE": smoothness_max_jump,
        "valid_intensity_bins": int(np.sum(valid_bins)),
        "valid_pixels": int(np.sum(counts)),
    }


# ---------------------------------------------------------------------
# 5. PROCESS ALL MATCHED IMAGES
# ---------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    triplets = match_image_files()
    rows = []

    for image_id, original_path, viridis_path, saliency_path in tqdm(
        triplets, desc="Intrinsic evaluation", unit="image"
    ):
        # print(f"\nProcessing: {image_id}")

        try:
            original = read_grayscale(original_path)
            viridis = read_color_rgb(viridis_path)
            saliency = read_color_rgb(saliency_path)

            for method, color_image in [
                ("Viridis", viridis),
                ("Saliency", saliency),
            ]:
                metrics = calculate_metrics(original, color_image)
                row = {"image_id": image_id, "method": method, **metrics}
                rows.append(row)

                # print(
                #     f"  {method}: "
                #     f"Uniformity CV={metrics['uniformity_CV']:.4f}, "
                #     f"Discriminability={metrics['discriminability_DeltaE_mean']:.3f}, "
                #     f"Luminance rho={metrics['luminance_spearman_rho']:.4f}, "
                #     f"Smoothness jump={metrics['smoothness_mean_DeltaE']:.3f}"
                # )

        except Exception as exc:
            print(f"  SKIPPED {image_id}: {exc}")

    if not rows:
        raise RuntimeError("No images were successfully evaluated.")

    results = pd.DataFrame(rows)
    per_image_path = OUTPUT_DIR / "per_image_metrics.csv"
    results.to_csv(per_image_path, index=False)

    # Mean and standard deviation across images, separately for each method.
    numeric_columns = results.select_dtypes(include=[np.number]).columns.tolist()

    summary = results.groupby("method")[numeric_columns].agg(["mean", "std"])
    summary_path = OUTPUT_DIR / "summary_metrics.csv"
    summary.to_csv(summary_path)

    # Paired difference: Saliency minus Viridis for each image.
    # Positive/negative interpretation depends on the metric.
    wide = results.pivot(index="image_id", columns="method", values=numeric_columns)
    paired_rows = []

    for metric in numeric_columns:
        if ("Saliency" in wide[metric].columns and
                "Viridis" in wide[metric].columns):
            difference = wide[metric]["Saliency"] - wide[metric]["Viridis"]
            paired_rows.append({
                "metric": metric,
                "mean_Saliency_minus_Viridis": difference.mean(),
                "std_paired_difference": difference.std(),
                "number_of_pairs": difference.notna().sum(),
            })

    paired = pd.DataFrame(paired_rows)
    paired_path = OUTPUT_DIR / "paired_comparison.csv"
    paired.to_csv(paired_path, index=False)

    # Distribution plots: each dot/box represents the per-image metric values.
    plot_metrics = [
        "uniformity_CV",
        "adjacent_DeltaE_mean",
        "adjacent_DeltaE_std",
        "discriminability_DeltaE_mean",
        "discriminability_DeltaE_median",
        "discriminability_above_threshold_percent",
        "luminance_spearman_rho",
        "increasing_lightness_steps_percent",
        "smoothness_mean_DeltaE",
        "smoothness_max_DeltaE",
    ]

    for metric in plot_metrics:
        plt.figure(figsize=(7, 5))
        data = [
            results.loc[results["method"] == method, metric].dropna().values
            for method in ["Viridis", "Saliency"]
        ]
        plt.boxplot(data, tick_labels=["Viridis", "Saliency"], showmeans=True)
        plt.ylabel(metric)
        plt.title(f"Intrinsic metric comparison: {metric}")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"metric_{metric}.png", dpi=200)
        plt.close()

    print("\nEvaluation completed.")
    print(f"Per-image results: {per_image_path}")
    print(f"Summary results:   {summary_path}")
    print(f"Paired comparison: {paired_path}")
    print(f"Plots folder:      {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
