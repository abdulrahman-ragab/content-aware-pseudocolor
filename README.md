# Content-Aware Pseudocolor for Chest X-Ray Images

This project compares fixed Viridis pseudocoloring with a Grad-CAM-guided, content-aware coloring method on NIH ChestX-ray14 images. The workflow prepares a selected project cohort, creates patient-separated train/validation/test CSVs, generates method outputs, and evaluates color quality and localization.

## Project layout

```text
src/
  data_import/             # Build the project cohort and metadata CSV
  preprocessing/           # Patient-aware train/validation/test splitting
  shared_preprocessing/    # Common image discovery and grayscale decoding
  methods/
    baseline/              # Fixed Viridis mapping
    saliency/              # ResNet50, Grad-CAM, and saliency coloring
  visualization/           # Comparison visualization code
  evaluation/              # Intrinsic, ROI, and cross-representation evaluation
data/
  source/                  # Downloaded/extracted NIH source data (not committed)
  prepared/                # Selected images, annotations, project_images.csv, splits/
results/                   # Method outputs and evaluation artifacts (not committed)
models/checkpoints/        # Pretrained model checkpoints (not committed)
```

## Setup

Use Python 3.11 or a compatible Python version. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r src\requirements-saliency.txt
```

Place the already downloaded NIH dataset in `data/source`. It should contain `Data_Entry_2017.csv`, `BBox_List_2017.csv`, and the `images_*/images` folders. Put the trained Grad-CAM classifier checkpoint at:

```text
models/checkpoints/best_resnet50.pth
```

Checkpoints and datasets are excluded from Git because of their size and/or licensing. Obtain them separately and follow the NIH dataset terms.

## 1. Build the prepared project dataset

The builder selects every box-annotated image. For patients with no box image, it selects one non-box image using the existing rule: lowest integer `Follow-up #`, then `Image Index` as the tie-breaker. It copies selected images and writes source metadata, a box flag, relative image path, and serialized box annotations to `data/prepared/project_images.csv`.

```powershell
.\.venv\Scripts\python.exe src\data_import\dataset_build.py --source-dir data\source --output-dir data\prepared
```

Prepared files include:

```text
data/prepared/
  project_images.csv
  bounding_box_images/images/
  bounding_box_images/metadata/BBox_List_2017.csv
  one_per_patient/images/
  one_per_patient/metadata/Data_Entry_2017.csv
```

The builder does not overwrite its generated outputs. Move or rename existing generated cohort outputs before rebuilding.

## 2. Create train, validation, and test splits

The split script reads `project_images.csv`, parses `is_bounding_box` as a boolean, and writes `train.csv`, `val.csv`, and `test.csv` under `data/prepared/splits`. The intended test policy prioritizes box images and fills to the configured test fraction with non-box images. Patient separation is checked across splits.

```powershell
.\.venv\Scripts\python.exe src\preprocessing\split_dataset.py
```

Review the printed counts and integrity checks. If changing split settings or regenerating, move the previous split CSVs aside first if the script refuses to overwrite them.

## 3. Generate baseline Viridis test outputs

The standalone baseline runner reads `data/prepared/splits/test.csv` and writes an output with the original filename for every test image:

```powershell
.\.venv\Scripts\python.exe src\methods\baseline\baseline.py
```

Output: `results/baseline/test/`.

## 4. Generate saliency test outputs

This step uses the existing trained checkpoint; it does not train the model. It processes every row of `test.csv`, saving content-aware pseudocolor images, Jet overlays, and numeric saliency maps:

```powershell
.\.venv\Scripts\python.exe src\methods\saliency\run_saliencyColoring.py
```

Outputs:

```text
results/saliency/test/
  images/       # Saliency-guided Viridis coloring; use for color-quality comparison
  jet_overlay/  # Grad-CAM attention visualization
  arrays/       # Continuous saliency maps (.npy)
```

## 5. Evaluate outputs

### Intrinsic color-mapping metrics

Compares baseline and saliency-colored outputs with their original test images. It reports perceptual uniformity, discriminability, luminance ordering, and smoothness, with per-image CSVs and figures.

```powershell
.\.venv\Scripts\python.exe src\evaluation\intrinsicEvaluation.py
```

Output: `results/evaluation/intrinsic/`.

### Bounding-box ROI localization

Compares thresholded continuous saliency maps with NIH box annotations for box-annotated test images. It reports IoU, precision, recall, and localization error and saves sample figures.

```powershell
.\.venv\Scripts\python.exe src\evaluation\roi_localization.py
```

Output: `results/evaluation/roi_localization/`.

### Grayscale-trained classifier cross-representation experiment

The separate experiment script trains and validates on grayscale train/validation data, then evaluates the same model on grayscale, Viridis RGB, and saliency RGB test images. Color representations are kept RGB during testing.

```powershell
.\.venv\Scripts\python.exe src\evaluation\cross_representation_classifier.py
```

Output: `results/evaluation/cross_representation/test_metrics.csv` and checkpoint `models/checkpoints/grayscale_experiment.pth`.

## Methods and results

### Methods

The project first selects every NIH image with a bounding-box annotation. For patients without a box-annotated image, it adds one non-box image using the lowest follow-up number, with image filename as the tie-breaker. The resulting cohort index is `data/prepared/project_images.csv`. Splits are made by patient to avoid placing a patient's images in multiple partitions; box images are prioritized for the test partition, with non-box images used to reach the target test size.

The **baseline** applies OpenCV's fixed 256-entry Viridis lookup table to each native-resolution grayscale intensity. The **saliency method** uses a pretrained ResNet50 multi-label classifier and Grad-CAM at `layer3[-1]`. Its continuous saliency map is normalized to [0, 1], then controls a blend from grayscale toward the Viridis color for that pixel's original intensity. A separate Jet overlay is saved to visualize the Grad-CAM map; it is not the saliency pseudocolor output used in intrinsic color comparison.

The evaluation has three parts. Intrinsic color metrics compare grayscale-to-color behavior of Viridis and saliency pseudocolor outputs. ROI localization thresholds continuous saliency maps and compares predicted regions with NIH box annotations. The cross-representation experiment trains and validates a classifier on grayscale images, then tests the same checkpoint on grayscale, Viridis RGB, and saliency RGB representations.

### Intrinsic color-mapping results

On the current test set, Viridis has lower mean uniformity CV (**0.166**) than saliency coloring (**0.402**), indicating more consistent perceptual color steps across intensity bins. Viridis also has higher mean discriminability Delta E (**4.749** vs. **3.671**) and a higher percentage above the selected Delta E threshold (**100.0%** vs. **94.2%**). Mean luminance Spearman correlation remains close to 1 for both (**1.000** for Viridis; **0.99998** for saliency), and increasing-lightness steps are high (**100.0%** and **99.8%**, respectively). The saliency output has higher mean smoothness-change measures, consistent with more variable transitions across images. These metrics indicate that saliency coloring largely preserves intensity ordering, while fixed Viridis is more uniform and consistently discriminable.

The box plots below show per-image distributions. Green triangles mark means, orange lines mark medians, and circles show outliers.

| Uniformity | Discriminability | Luminance ordering | Smoothness |
|---|---|---|---|
| ![Uniformity CV](results/evaluation/intrinsic/metric_uniformity_CV.png) | ![Mean discriminability](results/evaluation/intrinsic/metric_discriminability_DeltaE_mean.png) | ![Luminance rank correlation](results/evaluation/intrinsic/metric_luminance_spearman_rho.png) | ![Mean smoothness change](results/evaluation/intrinsic/metric_smoothness_mean_DeltaE.png) |

### Bounding-box localization results

The current ROI evaluation reports mean IoU **0.137**, precision **0.168**, recall **0.595**, and centroid localization error **231 px**. This indicates that thresholded saliency regions cover some annotated box area, but also include considerable area outside the boxes and have limited overlap overall. Grad-CAM is derived from a disease classifier rather than trained as a box detector, so these scores measure agreement with the annotations, not detection performance from a localization-trained model. Threshold choice affects these metrics and should be reported with the results.

![ROI localization examples: original image, Jet overlay, and ground-truth/predicted region overlap](results/evaluation/roi_localization/roi_comparison_samples.png)

Full per-image and summary metric tables are in `results/evaluation/intrinsic/` and `results/evaluation/roi_localization/`.

## Notes

- Always use the same prepared test split and labels when comparing methods.
- `images/` under saliency is the content-aware coloring output; `jet_overlay/` is a visualization of Grad-CAM attention.
- The baseline and saliency output filenames retain the original image names so outputs can be matched by ID.
- Evaluation metrics describe different properties. Intrinsic color metrics measure intensity-to-color behavior; ROI metrics assess spatial overlap with the available box annotations.
- The saliency model is a disease classifier with Grad-CAM explanations, not a detector trained to reproduce box annotations. ROI localization scores should be interpreted accordingly.
