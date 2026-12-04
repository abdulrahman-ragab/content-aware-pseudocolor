#!/usr/bin/env python3

# Intrinsic evaluation for grayscale -> pseudo-color mappings.

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_index(folder: Path):
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED]
    return {p.stem: p for p in files}


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {path}")
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        # Preserve the actual dynamic range by scaling the image's own range.
        # For standard 8-bit X-rays this branch is not used.
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def rgb_to_lab(rgb):
    # OpenCV float RGB input is in [0, 1]; output L* is [0, 100].
    rgb_f = rgb.astype(np.float32) / 255.0
    return cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)


def make_profile(gray, lab, n_bins):
    """Mean Lab color for each grayscale-intensity bin; empty bins remain NaN."""
    edges = np.linspace(0, 256, n_bins + 1)
    bin_id = np.clip(np.digitize(gray.ravel(), edges[1:-1]), 0, n_bins - 1)
    flat_lab = lab.reshape(-1, 3)
    profile = np.full((n_bins, 3), np.nan, dtype=np.float64)
    counts = np.bincount(bin_id, minlength=n_bins)

    for b in range(n_bins):
        if counts[b]:
            profile[b] = flat_lab[bin_id == b].mean(axis=0)

    return profile, counts


def fill_profile(profile):
    """Interpolate missing intensity bins; return None if fewer than 2 are populated."""
    p = profile.copy()
    valid = np.where(np.isfinite(p[:, 0]))[0]
    if len(valid) < 2:
        return None
    x = np.arange(len(p))
    for channel in range(3):
        p[:, channel] = np.interp(x, valid, p[valid, channel])
    return p


def profile_metrics(profile, n_bins):
    p = fill_profile(profile)
    if p is None:
        return {}

    d = np.diff(p, axis=0)
    delta_e = np.linalg.norm(d, axis=1)
    mean_de = float(np.mean(delta_e))
    std_de = float(np.std(delta_e))
    cv_de = float(std_de / mean_de) if mean_de > 1e-12 else 0.0

    # A CIE76 Delta-E of 2.3 is often used as an approximate just-noticeable
    # difference under controlled viewing; here it is a descriptive threshold.
    discriminable_pct = float(np.mean(delta_e >= 2.3) * 100.0)

    lightness = p[:, 0]
    violations = np.diff(lightness) < 0
    return {
        "perceptual_uniformity_cv_deltaE": cv_de,
        "adjacent_bin_deltaE_mean": mean_de,
        "adjacent_bin_deltaE_median": float(np.median(delta_e)),
        "adjacent_bin_deltaE_min": float(np.min(delta_e)),
        "adjacent_bin_deltaE_ge_2p3_pct": discriminable_pct,
        "luminance_spearman_profile": float(spearmanr(np.arange(n_bins), lightness).statistic),
        "luminance_order_violations_pct": float(np.mean(violations) * 100.0),
        "color_smoothness_second_difference": float(
            np.mean(np.linalg.norm(np.diff(p, n=2, axis=0), axis=1))
        ),
    }


def evaluate_method(pairs, n_bins, method_name):
    """Evaluate images separately, then calculate equal-weight image-level statistics."""
    profiles = []
    rows = []

    for stem, gray_path, method_path in pairs:
        gray = read_gray(gray_path)
        rgb = read_rgb(method_path)
        if gray.shape != rgb.shape[:2]:
            raise ValueError(
                f"Dimension mismatch for '{stem}': gray {gray.shape}, "
                f"{method_name} {rgb.shape[:2]}. Align the files before evaluation."
            )

        lab = rgb_to_lab(rgb)
        profile, _ = make_profile(gray, lab, n_bins)
        profiles.append(profile)

        metrics = profile_metrics(profile, n_bins)
        if metrics:
            metrics["luminance_spearman_pixels"] = float(
                spearmanr(gray.ravel(), lab[:, :, 0].ravel()).statistic
            )
            metrics["image"] = stem
            rows.append(metrics)

    per_image = pd.DataFrame(rows)
    numeric_cols = [
        c for c in per_image.columns
        if c != "image" and pd.api.types.is_numeric_dtype(per_image[c])
    ]

    # Each image has equal weight, regardless of its pixel count.
    summary = {}
    for col in numeric_cols:
        values = per_image[col].dropna()
        summary[f"{col}_mean"] = float(values.mean()) if len(values) else np.nan
        summary[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary[f"{col}_median"] = float(values.median()) if len(values) else np.nan

    valid_profiles = [fill_profile(p) for p in profiles]
    valid_profiles = [p for p in valid_profiles if p is not None]
    mean_profile = np.mean(np.stack(valid_profiles), axis=0) if valid_profiles else None

    return summary, per_image, mean_profile


def save_profile_plot(profiles, out_path):
    plt.figure(figsize=(9, 5))
    for name, profile in profiles.items():
        if profile is not None:
            plt.plot(profile[:, 0], label=f"{name}: L*")
    plt.xlabel("Grayscale intensity bin (dark to bright)")
    plt.ylabel("Mean CIELAB lightness L*")
    plt.title("Intensity-conditioned lightness response")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_delta_plot(profiles, out_path):
    plt.figure(figsize=(9, 5))
    for name, profile in profiles.items():
        if profile is not None:
            de = np.linalg.norm(np.diff(profile, axis=0), axis=1)
            plt.plot(np.arange(1, len(de) + 1), de, label=name)
    plt.xlabel("Adjacent grayscale intensity bin")
    plt.ylabel("CIE76 Delta-E")
    plt.title("Perceptual color change across grayscale intensity")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_metric_chart(summary, out_path):
    """Plot image-level means with standard-deviation error bars."""
    metrics = [
        ("perceptual_uniformity_cv_deltaE", "Uniformity CV\\n(lower is better)"),
        ("adjacent_bin_deltaE_mean", "Mean adjacent ΔE\\n(higher = more separation)"),
        ("luminance_spearman_pixels", "Pixel luminance Spearman\\n(closer to +1 is better)"),
        ("color_smoothness_second_difference", "Color smoothness\\n(lower is smoother)"),
    ]
    methods = list(summary.keys())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        means = [summary[m].get(f"{key}_mean", np.nan) for m in methods]
        stds = [summary[m].get(f"{key}_std", 0.0) for m in methods]
        ax.bar(methods, means, yerr=stds, capsize=5)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Intrinsic pseudo-color evaluation (mean ± SD across images)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_paired_metric_plot(base_df, ours_df, out_path):
    """Plot paired per-image results to show image-to-image variation."""
    metrics = [
        ("perceptual_uniformity_cv_deltaE", "Uniformity CV"),
        ("adjacent_bin_deltaE_mean", "Mean adjacent ΔE"),
        ("luminance_spearman_pixels", "Pixel luminance Spearman"),
        ("color_smoothness_second_difference", "Color smoothness"),
    ]
    merged = base_df.merge(ours_df, on="image", suffixes=("_baseline", "_ours"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        for _, row in merged.iterrows():
            ax.plot(
                [0, 1],
                [row[f"{key}_baseline"], row[f"{key}_ours"]],
                marker="o",
                alpha=0.65,
            )
        ax.set_xticks([0, 1], ["Viridis", "Saliency-aware"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Paired per-image metric comparison")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_examples(pairs, baseline_dir, ours_dir, out_dir, max_examples=3):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (stem, gray_path, _) in enumerate(pairs[:max_examples], start=1):
        gray = read_gray(gray_path)
        base = read_rgb(image_index(baseline_dir)[stem])
        ours = read_rgb(image_index(ours_dir)[stem])
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("Original grayscale")
        axes[1].imshow(base)
        axes[1].set_title("Fixed-LUT baseline")
        axes[2].imshow(ours)
        axes[2].set_title("Saliency-aware (partial)")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(stem)
        fig.tight_layout()
        fig.savefig(out_dir / f"{i:02d}_{stem}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate intrinsic pseudo-color mapping metrics.")
    parser.add_argument("--gray-dir", required=True, type=Path, help="Original grayscale images folder")
    parser.add_argument("--baseline-dir", required=True, type=Path, help="Fixed-LUT RGB output folder")
    parser.add_argument("--ours-dir", required=True, type=Path, help="Saliency-aware RGB output folder")
    parser.add_argument("--out-dir", default=Path("evaluation_results"), type=Path)
    parser.add_argument("--bins", default=32, type=int, help="Intensity bins (default: 32)")
    parser.add_argument("--examples", default=3, type=int)
    args = parser.parse_args()

    for folder in (args.gray_dir, args.baseline_dir, args.ours_dir):
        if not folder.is_dir():
            raise SystemExit(f"Folder does not exist: {folder}")

    gray_idx = image_index(args.gray_dir)
    base_idx = image_index(args.baseline_dir)
    ours_idx = image_index(args.ours_dir)
    common = sorted(set(gray_idx) & set(base_idx) & set(ours_idx))
    if not common:
        raise SystemExit(
            "No matching filenames found. Each image must have the same filename stem "
            "in grayscale, baseline, and ours folders."
        )

    base_pairs = [(s, gray_idx[s], base_idx[s]) for s in common]
    ours_pairs = [(s, gray_idx[s], ours_idx[s]) for s in common]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_metrics, base_per_image, base_profile = evaluate_method(
        base_pairs, args.bins, "Baseline"
    )
    ours_metrics, ours_per_image, ours_profile = evaluate_method(
        ours_pairs, args.bins, "Ours"
    )

    summary = {"Baseline (Viridis)": base_metrics, "Ours (saliency-aware)": ours_metrics}
    pd.DataFrame(summary).T.to_csv(args.out_dir / "intrinsic_summary_mean_std.csv", index_label="method")
    base_per_image.assign(method="Baseline (Viridis)").to_csv(
        args.out_dir / "baseline_per_image.csv", index=False
    )
    ours_per_image.assign(method="Ours (saliency-aware)").to_csv(
        args.out_dir / "ours_per_image.csv", index=False
    )

    with open(args.out_dir / "intrinsic_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_images": len(common),
            "n_bins": args.bins,
            "aggregation": "equal-weight mean and sample standard deviation across per-image metrics",
            "metrics": summary
        }, f, indent=2)

    save_profile_plot(
        {"Baseline (Viridis)": base_profile, "Ours (saliency-aware)": ours_profile},
        args.out_dir / "luminance_profiles.png",
    )
    save_delta_plot(
        {"Baseline (Viridis)": base_profile, "Ours (saliency-aware)": ours_profile},
        args.out_dir / "deltaE_profiles.png",
    )
    save_metric_chart(summary, args.out_dir / "metric_comparison.png")
    save_paired_metric_plot(
        base_per_image, ours_per_image, args.out_dir / "paired_per_image_metrics.png"
    )
    save_examples(base_pairs, args.baseline_dir, args.ours_dir,
                  args.out_dir / "qualitative_examples", args.examples)

    print(f"Evaluated {len(common)} matched images.")
    print(f"Results saved to: {args.out_dir.resolve()}")
    print("\nAggregate metrics:")
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
