# content-aware-pseudocolor

## Application CLI: get `my_dataset`

The CLI prepares `data\my_dataset` from one of two explicitly chosen sources.
Run from the repository root:

```powershell
# Option 1: download the prepared my_dataset.zip shared on Google Drive ("Anyone with the link")
.\.venv\Scripts\python.exe src\main.py dataset prepare --source drive --drive-url "<Drive share link or file ID>"

# Option 2: download the full NIH dataset from Kaggle and build my_dataset from it
.\.venv\Scripts\python.exe src\main.py dataset prepare --source kaggle

# Check an existing prepared dataset
.\.venv\Scripts\python.exe src\main.py dataset validate
```

- The Drive link can instead be set once in the `MY_DATASET_DRIVE_URL` environment
  variable. No Google login is needed. The ZIP is cached at
  `data\dataset\my_dataset.zip` (`--archive` to change); an existing valid ZIP there
  is reused without network access, so a manually downloaded copy also works.
- The ZIP may hold the cohorts at its root or inside one `my_dataset\` folder. It is
  extracted into a temporary staging folder, validated (required metadata CSVs,
  every listed image present and no unlisted images, annotations matching
  metadata, disjoint cohorts), and only then moved to `--output-dir`. An
  `acquisition.json` records the Drive file ID and archive SHA-256.
- The Kaggle route uses the existing pipeline described under *Dataset utilities*
  and then applies the same validation.
- If the output folder already exists, it is validated and reused, never
  overwritten. A Drive failure never falls back to the much larger Kaggle download.

The same workflow is available from Python through
[`DatasetManager`](src/dataImport/dataset_manager.py):

```python
from src.dataImport.dataset_manager import DatasetManager

manager = DatasetManager("drive", drive_url="<Drive share link or file ID>")  # or DatasetManager("kaggle")
summary = manager.ensure()  # or the steps: manager.fetch(); manager.prepare(); manager.validate()
# Use manager.create() instead to reject an already existing dataset.
```

The application code, including dataset preparation, is contained in `src`.
When shipping `src` on its own, install its dependencies in the target environment:

```powershell
python -m pip install -r src\requirements.txt
```

Data and output directories are created
alongside the shipped `src` folder by default; use CLI path options to override them.

See the [main application architecture and implementation plan](docs/application-architecture.md)
for the system diagrams and the phased integration of both methods.
The saliency method additionally needs PyTorch and a trained checkpoint; see
[Saliency method](#saliency-method).

## Application CLI: run pseudocolor methods

```powershell
# Process a whole cohort (recursive PNG discovery)
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\one_per_patient\images --output-dir data\processed\runs\viridis --method viridis

# Process one image, without comparison panels
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\bounding_box_images\images\00000032_037.png --output-dir data\processed\runs\one --gallery-size 0
```

Each image is decoded once by the shared preprocessing. Each method then applies
its own preprocessing (Viridis: validation only, intensities unchanged), colors the
image, and its result is checked to be native-resolution RGB. Images are processed
in parallel by `--workers` threads (default: up to 8); only that many images are in
memory at once, and the manifest keeps the sorted input order. On 880 real
1024×1024 NIH images, 8 workers took 20.6 s versus 66.2 s with `--workers 1`.
Methods that are not thread-safe declare `parallel_safe=False`; their method
execution is serialized while image reading and writing can still use the worker pool.
A method may instead serialize only its own unsafe step (saliency locks only Grad-CAM).

The run folder must be new or empty and must not overlap the input:

```text
<output-dir>\
  <method>\images\<source-relative-path>.png        primary result of every method
  <method>\<name>\<source-relative-path>.png        extra named images (saliency: jet_overlay)
  <method>\arrays\<source-relative-path>.npz        numeric arrays (saliency: float32 map)
  <method>\comparisons\<source-relative-path>.png   first --gallery-size images (default 10)
  manifest.json                                     written last, only on success
```

Repeat `--method` to select more than one registered method in a run; each image
is decoded once and passed to each selected method:

```powershell
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\bounding_box_images\images --output-dir data\processed\runs\comparison --method viridis --method saliency
```

The manifest uses schema version 3 and records each method's settings and each
image's output, extra named images, optional comparison, optional numeric-array
archive, and method-specific details. Numeric arrays are stored losslessly as NPZ files.
Library versions, worker count, elapsed time, and each image's size are recorded
as well.
A failed run stops pending images, exits with status 1, and leaves no manifest;
choose a new output folder for the retry. New methods are registered in the
`METHODS` table of [methods.py](src/methods.py). Method implementations are
created only after their availability checks pass, so unavailable model
dependencies and checkpoints fail before output creation.

## Saliency method

`--method saliency` explains the classifier's **top-predicted class** with Grad-CAM
on the ResNet50 `layer3[-1]` block and writes two images for every input:

- `saliency\images\`: **saliency-driven pseudocolor**. Each pixel is blended from
  gray toward the fixed Viridis color of its own intensity:
  `gray + w * (Viridis(gray) - gray)`, with
  `w = clip((saliency - 0.15) / 0.85, 0, 1)`. Non-salient regions stay gray and
  salient regions use the baseline colors, so intensity order is kept where color appears.
- `saliency\jet_overlay\`: the Grad-CAM Jet heatmap over gray, with alpha
  `0.65 * w` (the prototype's overlay, rendered natively with OpenCV).

The numeric saliency map (float32, native H?W, range 0-1) is saved in
`saliency\arrays\`. The predicted class, its probability, and all 14 class
probabilities are recorded in the manifest; the gallery comparison shows the
original, the Jet overlay, and the pseudocolor side by side.

Model input follows training: PIL bilinear resize to 224?224, three-channel
grayscale, ImageNet normalization. One forward and backward pass per image
selects the top class and computes Grad-CAM, which is upsampled directly to the
native size. Only the Grad-CAM step is serialized; coloring and PNG writing
run in parallel. CUDA is used when available.

```powershell
# Optional dependencies (CPU build), then run with a trained checkpoint
.\.venv\Scripts\python.exe -m pip install -r src\requirements-saliency.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\bounding_box_images\images --output-dir data\processed\runs\saliency --method saliency --checkpoint src\saliency\results\checkpoints\best_resnet50.pth
```

`--checkpoint` defaults to `src\saliency\results\checkpoints\best_resnet50.pth`,
the file written by `src\saliency\cnn_model.py`. The checkpoint is loaded with
`torch.load(weights_only=True)` and must contain `model_state_dict` (and, if
present, the same 14 `disease_classes`). Missing packages or a missing checkpoint
fail before any output is created. Viridis-only runs never import PyTorch.

The model, input transform, and Grad-CAM are shared with the training and demo
scripts through [core.py](src/saliency/core.py); the coloring functions are in
[mapping.py](src/saliency/mapping.py) and the application adapter in
[runner.py](src/saliency/runner.py).

## Shared preprocessing

[`src/shared_preprocessing`](src/shared_preprocessing/preprocessing.py) supplies the
common input preparation for pseudocolor methods:

```python
from pathlib import Path
from src.shared_preprocessing import discover_pngs, read_grayscale

for path in discover_pngs(Path("data/my_dataset/one_per_patient/images")):
    grayscale = read_grayscale(path)  # Native-resolution H x W uint8 array.
```

`discover_pngs` accepts a single PNG or a directory, recursively finds PNGs
(case-insensitive extension), and sorts by source-relative path. Missing inputs,
unsupported single-file extensions, and directories without PNGs raise errors.
`read_grayscale` preserves the original pixels using the decoding policy below.
There is no resizing, denoising, contrast adjustment, or intensity normalization.
CNN-specific transforms remain separate from this shared native-resolution input.

The loader accepts native 8-bit grayscale PNGs and grayscale stored as RGB/RGBA,
but only when all three color channels are identical and any alpha channel is
fully opaque (255). It takes one identical channel without changing intensities
and logs this decoding step. True-color, transparent, 16-bit, and corrupt images
are rejected rather than silently converted. The run manifest records this policy.

Some NIH PNGs have an inconsistent embedded ICC profile, which can cause a libpng
warning. The loader works with decoded pixel values, not color-profile transforms;
acceptance still requires the grayscale checks above. Original files are unchanged.

## Fixed Viridis baseline

[baseline.py](src/baseline/baseline.py) is the CPU-only Viridis method, run through
`src\main.py run --method viridis`. It contains only pure image functions:

- `prepare_viridis_input`: its method-specific preprocessing; validates a non-empty
  2-D `uint8` image without changing intensities or size.
- `colorize_viridis`: OpenCV's fixed 256-entry Viridis lookup table, returned as RGB.
  A given 8-bit intensity always maps to the same color, independent of the image.
- `apply_viridis`: validation plus coloring, for direct use.
- `render_comparison`: a native-resolution original-versus-Viridis panel with a
  labeled fixed 0-255 colorbar.

The application handles file discovery, decoding, PNG writing, and manifests.

Tests use temporary synthetic PNGs and cover grayscale RGB/RGBA decoding,
transparency rejection, LUT consistency, comparison panels, file round trips,
and serial and parallel runs:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Dataset utilities

### One-command local setup

After cloning the repository, create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Each colleague needs their own Kaggle credentials, configured outside the
repository: use `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables or
`kaggle.json` in the Kaggle configuration directory (normally
`C:\Users\<username>\.kaggle` on Windows). The pinned Kaggle client also supports
`KAGGLE_API_TOKEN`. Never share or commit credentials.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe dataset_local_build.py
```

This calls the three reusable modules in order:

1. `download_dataset()` downloads `nih-chest-xrays/data/3`, showing Kaggle's
   download progress, or reuses the existing local ZIP without authentication.
2. `extract_archive()` extracts or verifies cached files with byte-level progress.
3. `build_dataset()` copies the disjoint cohorts with image-count progress.

The resulting layout is:

```text
data/
  dataset/nih_chest_xray/
    data.zip
    extracted/
  my_dataset/
    manifest.json
    bounding_box_images/
      images/
      metadata/   # filtered Data_Entry_2017.csv, BBox_List_2017.csv, README.txt
    one_per_patient/
      images/
      metadata/   # filtered Data_Entry_2017.csv, README.txt
```

For the inspected NIH release, expect 880 bounding-box images (984 annotation
rows), 30,747 earliest non-box images, and zero image overlap: 31,627 unique images.
The 58 patients without non-box images appear only in the bounding-box cohort.
Patients can still occur in both folders; train/validation/test assignment must
group by Patient ID across both.

The selection is deterministic: exclude every box-annotated image, then select
the lowest integer `Follow-up #` per patient, breaking ties by `Image Index`.
The generated manifest records the selection rule and actual counts.
Missing required files or malformed metadata fail explicitly.

New downloads are pinned to dataset version 3. A pre-existing ZIP is assumed to
come from that same release; it is checked for readable ZIP metadata and required
CSVs, then its member CRCs are verified during extraction. Invalid cached archives
are reported, not silently replaced. Failed downloads do not publish partial ZIPs;
retrying a failed new download starts again.

The entry point refuses an existing custom output before starting any expensive
work; choose a different `--output-dir` to build again. It accepts `--archive`
and `--extracted-dir` too. Archive and extracted files are retained, so allow
roughly 105 GB free on a fresh machine for the ZIP, extraction, and selected
copies, plus filesystem overhead. No large dataset is included in Git.

### Running stages separately

The modules expose callable functions without starting downloads or builds on
import, and retain their individual command-line interfaces:

```powershell
.\.venv\Scripts\python.exe -m src.dataImport.dataset_download
.\.venv\Scripts\python.exe -m src.dataImport.dataset_extract
.\.venv\Scripts\python.exe -m src.dataImport.dataset_build
```

The downloaded archive is expected at
`data/dataset/nih_chest_xray/data.zip`. Extract it with a byte-level progress bar:

```powershell
.\.venv\Scripts\python.exe -m src.dataImport.dataset_extract
```

By default, files are extracted to
`data/dataset/nih_chest_xray/extracted`. Choose another archive or destination
with `--archive` and `--output-dir`. Existing files are reused only after their
size and ZIP CRC are verified, so rerunning safely resumes an interrupted
extraction. New files are written through temporary files and atomically moved
into place. Unsafe paths and ZIP symlinks are rejected.

The full archive expands to approximately 45 GB, so ensure sufficient additional
free disk space before extraction. `tqdm` provides the progress display.

To prepare the project cohorts after extraction, run:

```powershell
.\.venv\Scripts\python.exe -m src.dataImport.dataset_build
```

The default output is `data/my_dataset/`, with `bounding_box_images/` and
`one_per_patient/`, each containing `images/` and `metadata/`. Cohorts are
disjoint by filename. The one-per-patient cohort selects the earliest
non-bounding-box image (lowest `Follow-up #`, then filename); patients with no
eligible image are recorded and omitted. Use `--source-dir` or `--output-dir`
to select different paths. The builder refuses to overwrite an existing output.
