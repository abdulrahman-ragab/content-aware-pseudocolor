# content-aware-pseudocolor

## Fixed Viridis baseline

The CPU-only baseline uses OpenCV's fixed 256-entry Viridis lookup table. A given
8-bit intensity always maps to the same RGB color, independent of the image.

### Run

Place the downloaded patient sample's images under `data/raw/images` (or directly
under `data/raw`). Keep its CSV under `data/raw/metadata`. PNG discovery is recursive;

```powershell
.\.venv\Scripts\python.exe src\baseline\baseline.py
```

```powershell
.\.venv\Scripts\python.exe src\baseline\baseline.py --input-dir data\raw\images --output-dir data\processed\viridis-sample --gallery-size 10
```

The default output is `data/processed/viridis`:

- `images/`: Viridis PNGs preserving source-relative paths and filenames.
- `comparisons/`: original grayscale versus Viridis for the first 10 sorted images,
  at native resolution, with a labeled 0-255 intensity colorbar.
- `manifest.json`: completed-run record containing input root, relative filenames,
  image sizes, library versions, and fixed processing settings.

### Input formats and reruns

The loader accepts native 8-bit grayscale PNGs and grayscale stored as RGB/RGBA,
but only when all three color channels are identical and any alpha channel is
fully opaque (255). It takes one identical channel without changing intensities
and logs this decoding step. True-color, transparent, 16-bit, and corrupt images
are rejected rather than silently converted. The run manifest records this policy.

Some NIH PNGs have an inconsistent embedded ICC profile, which can cause a libpng
warning. The loader works with decoded pixel values, not color-profile transforms;
acceptance still requires the grayscale checks above. Original files are unchanged.

The output directory must be new or empty. After a failed run, keep the partial
outputs separate and choose a new output folder, for example:

```powershell
.\.venv\Scripts\python.exe src\baseline\baseline.py --output-dir data\processed\viridis-validated
```

Tests use temporary synthetic PNGs and cover grayscale RGB/RGBA decoding,
transparency rejection, LUT consistency, file round trips, and batch processing:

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
.\.venv\Scripts\python.exe data\utils\dataset_download.py
.\.venv\Scripts\python.exe data\utils\dataset_extract.py
.\.venv\Scripts\python.exe data\utils\dataset_build.py
```

The downloaded archive is expected at
`data/dataset/nih_chest_xray/data.zip`. Extract it with a byte-level progress bar:

```powershell
.\.venv\Scripts\python.exe data\utils\dataset_extract.py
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
.\.venv\Scripts\python.exe data\utils\dataset_build.py
```

The default output is `data/my_dataset/`, with `bounding_box_images/` and
`one_per_patient/`, each containing `images/` and `metadata/`. Cohorts are
disjoint by filename. The one-per-patient cohort selects the earliest
non-bounding-box image (lowest `Follow-up #`, then filename); patients with no
eligible image are recorded and omitted. Use `--source-dir` or `--output-dir`
to select different paths. The builder refuses to overwrite an existing output.
