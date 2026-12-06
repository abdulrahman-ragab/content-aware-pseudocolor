# Main application: design and implementation plan

## 1. Scope and recommendation

Build a **local CLI modular application**, not microservices. Google Drive and
Kaggle are dataset sources; image processing runs against a validated local
`my_dataset` directory. Here, "dataset" means images, CSV metadata, and manifests,
not a database server.

The application should:

- Prepare `my_dataset` by downloading `my_dataset.zip` from Google Drive, or by
  downloading the full NIH dataset from Kaggle and applying the existing builder.
- Process a single grayscale PNG or a recursively discovered folder.
- Select fixed Viridis, content-aware mapping, or both.
- Export images, comparison galleries, and reproducible run records.
- Evaluate annotated images when the relevant metrics are implemented.

**Current implementation scope:** integrate the existing Viridis baseline.
Content-aware processing is a future extension, not an algorithm to implement
now. Requesting `content-aware` or `both` must fail explicitly before processing
or creating outputs while that extension is unavailable.

Training, a GUI, hosting, user accounts, a database server, and background job
infrastructure are outside scope. Integrate existing dataset utilities through
their callable functions while retaining their standalone CLIs.

### Why CLI first?

| Option | Decision |
| --- | --- |
| CLI with reusable Python service | Selected: testable, suitable for large downloads, folders, and reproducible experiments. |
| Browser or desktop GUI | Not requested; no UI framework dependency. |
| Hosted web application | Outside scope; Google Drive is a file source, not the application host. |

## 2. What already exists

| Component | Observed state | Design consequence |
| --- | --- | --- |
| [Baseline](../src/baseline/baseline.py) | Pure Viridis method: method-specific preprocessing (validation only), LUT coloring, comparison panel. No file I/O or CLI. | Registered in the application's method table; pixel behavior unchanged. |
| [Main entry point](../src/main.py) | `dataset prepare`, `dataset validate`, and `run` subcommands. | Keep it a thin argument-parsing layer over the services. |
| [Content-aware method](../src/methods/alg1.py) | Empty. | Declare the method unavailable; do not pretend to produce its outputs. |
| [Data processing](../src/dataProcessing/dataProcessing.py) | Empty. | Planned home for shared discovery and input preparation. |
| [Evaluation](../src/evaluation/metrics.py) | Empty. | Metrics are planned, not available today. |
| [Visualization](../src/visualization/visualize.py) | Empty. | Planned home for method-neutral comparison presentation. |
| [Configuration](../config/config.yaml) | Empty. | Prefer CLI options and recorded settings first; avoid introducing a YAML dependency without a need. |
| [Dependencies](../requirements.txt) | NumPy, headless OpenCV, tqdm, and Kaggle. | No model or UI framework is required for the first phase. |
| [Local dataset orchestrator](../dataset_local_build.py) | Legacy script delegating to the standalone dataset manager. | Existing strict creation behavior is preserved. |
| [Kaggle downloader](../src/dataImport/dataset_download.py) | Downloads pinned NIH release or reuses a structurally valid cached archive. | Retain authentication and archive publication behavior. Its raw-NIH validator does not validate `my_dataset.zip`. |
| [ZIP extractor](../src/dataImport/dataset_extract.py) | Checks paths, rejects symlinks, verifies member CRCs, and writes files atomically. | Reuse it in an isolated Drive staging directory, with additional prepared-dataset validation. |
| [Cohort builder](../src/dataImport/dataset_build.py) | Builds filename-disjoint bounding-box and one-per-patient cohorts. | Convert Kaggle's raw dataset once; do not rebuild an already prepared Drive archive. |

The [proposal](m1_proposal.tex) describes ResNet50 classification followed by
class-specific Grad-CAM and saliency-guided coloring. It does not define the
final coloring formula. That formula and its parameters remain an algorithm
design decision, separate from this application's architecture.

The [README](../README.md) describes two prepared, filename-disjoint cohorts that
can share patients. Its current cohort structure differs from the proposal's
earlier one-image-per-patient description. Use generated manifests and verified
metadata, not hard-coded proposal counts; any future split must group patients
across both cohorts.

## 3. Architecture diagram

Solid arrows describe the initial application. Dotted arrows show future work.
The content-aware node exists as an unavailable capability until implemented.

```mermaid
flowchart TB
    User["Researcher"]
    CLI["CLI entry point: src/main.py"]
    Prepare["Dataset preparation service"]
    Drive["Google Drive: my_dataset.zip"]
    Kaggle["Kaggle: full NIH dataset"]
    Local[("Validated local my_dataset")]
    Service["Application service: run request"]
    Preflight["Validate request and method availability"]
    Input["Discover and decode grayscale PNGs"]
    Registry["Explicit method selection"]
    Viridis["Viridis adapter: existing fixed LUT"]
    Content["Future content-aware adapter: unavailable now"]
    Evaluate["Future evaluation: images and annotations"]
    Visual["Comparison gallery"]
    Store["Result writer: images and run manifest"]
    Files[("Local run directory")]

    User --> CLI
    CLI --> Service
    CLI --> Prepare
    Drive --> Prepare
    Kaggle --> Prepare
    Prepare --> Local
    Local --> Input
    Service --> Preflight
    Preflight --> Input
    Service --> Registry
    Input --> Viridis
    Registry --> Viridis
    Registry -.-> Content
    Input -.-> Content
    Viridis --> Visual
    Content -.-> Visual
    Viridis --> Store
    Content -.-> Store
    Input -.-> Evaluate
    Viridis -.-> Evaluate
    Content -.-> Evaluate
    Evaluate -.-> Store
    Visual --> Store
    Store --> Files
```

### Responsibilities and boundaries

- **CLI entry point:** parse subcommands, display progress/errors, and return exit
  codes. No download or image-processing algorithms in argument parsing.
- **Dataset preparation service:** select the explicitly requested source,
  download/cache, extract/build, validate the prepared dataset, and return its
  local root. Never silently switch from Drive to a much larger Kaggle download.
- **Application service:** validate the request, select methods, iterate images,
  coordinate evaluation and export, and publish the completed manifest.
- **Input preparation:** deterministic PNG discovery and unchanged grayscale
  decoding, implemented in `src/shared_preprocessing` and reused by the baseline.
  Keep original pixels distinct from model-specific inputs.
- **Method adapters:** take image arrays and return method results. Do not manage
  output directories, render galleries, or launch training.
- **Evaluation:** compute explicitly defined measurements using original images,
  results, and optional annotations. It must not use boxes to guide coloring.
- **Visualization:** render labeled views. An adaptive saliency-guided result
  must not be presented with a misleading universal intensity-to-color legend.
- **Result writer:** preserve source-relative names, separate method outputs,
  and publish provenance only when the requested run has succeeded.

Dependency direction is CLI -> preparation/processing services -> reusable
components. Reusable components must not import the CLI.

### Dataset acquisition diagram

Both routes converge on the same validated local layout. They need not produce
byte-identical ZIPs, but must satisfy the same cohort and metadata contract.

```mermaid
flowchart TB
    CLI["CLI: dataset prepare with explicit source"]
    Source{"Source"}
    Drive["Google Drive: my_dataset.zip"]
    DriveCache["Download to temporary file and validate prepared ZIP"]
    Stage["Safe extraction into isolated staging directory"]
    Kaggle["Kaggle: full NIH dataset"]
    Raw["Reuse existing download_dataset"]
    Extract["Reuse existing extract_archive"]
    Build["Reuse existing build_dataset"]
    Validate["Validate cohort layout, manifest, metadata, and image references"]
    Ready[("Local data/my_dataset plus acquisition provenance")]
    Run["CLI: run single image or selected cohort"]

    CLI --> Source
    Source -->|drive| Drive
    Drive --> DriveCache
    DriveCache --> Stage
    Stage --> Validate
    Source -->|kaggle| Kaggle
    Kaggle --> Raw
    Raw --> Extract
    Extract --> Build
    Build --> Validate
    Validate --> Ready
    Ready --> Run
```

### Prepared dataset contract

```text
data\my_dataset\
  manifest.json
  bounding_box_images\
    images\
    metadata\                     Filtered entry CSV, bounding-box CSV, README
  one_per_patient\
    images\
    metadata\                     Filtered entry CSV, README
```

- Drive supplies the already built cohorts. Accept the contract at ZIP root or
  beneath one `my_dataset` wrapper folder; reject ambiguous/mixed roots.
- Require a readable manifest and the builder's required CSVs. Verify schema,
  counts, unique image identifiers, image/metadata correspondence, disjoint image
  cohorts, and the recorded selection rule. Do not assume patient-disjoint cohorts.
- Use generated manifests for actual counts. Do not accept a full NIH archive as
  a prepared archive simply because both are ZIP files.
- Download to temporary files on the destination filesystem, verify the ZIP is
  not an HTML login/confirmation page, and publish the cache only after validation.
  Record a streamed SHA-256 digest; compare it to a trusted expected digest when
  provided. A self-computed digest records identity, not source authenticity.
- Extract Drive archives only into app-owned staging. Preflight member paths,
  duplicate/case-colliding destinations, declared expanded size, and available
  disk space; use existing traversal, symlink, and CRC protections.
- Do not overwrite an existing dataset. Permit reuse only after validation and
  matching recorded source identity; otherwise request a new destination.
- Publish a Drive dataset by same-filesystem staging-directory rename after
  validation. The Kaggle route uses the dataset manager to build and verify its
  output; `build_local_dataset` delegates to that manager.
- Keep acquisition provenance separate from the builder's `manifest.json`:
  source type, non-secret file/release identity, archive digest, preparation
  settings, verified counts, and completion status. Processing manifests should
  reference this dataset identity.
- Display download bytes, extraction bytes, and build/validation progress.
  Preserve verified caches for retries; never report a partial dataset as ready.
- Google Drive access is confirmed as **Anyone with the link**. Use a
  link-accessible file download, with handling for Drive's confirmation responses;
  no Google login or OAuth setup is required for this scope. Permission changes,
  quota limits, and failed downloads must produce actionable errors, not trigger
  Kaggle automatically. Do not record confirmation tokens or signed download
  URLs in logs, manifests, or source code.
- Kaggle uses each user's external credentials through the existing client.
  The existing fresh-build estimate is roughly 105 GB free for the retained full
  archive, extracted dataset, and cohort copies; Drive needs its archive plus
  expanded cohort storage. Check actual sizes rather than promising fixed costs.

Preparation and processing are separate commands initially. Run preparation once,
then run multiple experiments offline against the validated local dataset.
Do not redownload data for each image or automatically delete large caches.

## 4. Per-image data-flow diagram

```mermaid
flowchart LR
    PNG["Input PNG"] --> Decode["Strict grayscale decoder"]
    Decode --> Original["Original uint8 grayscale: H x W"]
    Original --> LUT["Fixed 256-entry Viridis LUT"]
    LUT --> Base["RGB baseline: H x W x 3"]

    Original --> Prepare["Saliency preprocess: 224 x 224, 3-channel, ImageNet normalization"]
    Prepare --> Model["ResNet50 checkpoint: one forward and backward pass"]
    Model --> CAM["Grad-CAM at layer3[-1] for the top-predicted class"]
    CAM --> Align["Bilinear upsampling to H x W, min-max normalization"]
    Align --> Saliency["Float32 saliency: H x W, range 0 to 1"]
    Saliency --> Weight["w = clip((s - 0.15) / 0.85, 0, 1)"]
    Original --> Map["gray + w * (Viridis(gray) - gray)"]
    LUT --> Map
    Weight --> Map
    Map --> Adaptive["RGB saliency-driven pseudocolor: H x W x 3"]
    Saliency --> Jet["Jet heatmap over gray, alpha 0.65 * w"]
    Original --> Jet

    Original --> Gallery["Labeled comparison gallery"]
    Base --> Gallery
    Jet --> Gallery
    Adaptive --> Gallery
    Base --> Export["Lossless PNGs, NPZ saliency, and manifest"]
    Adaptive --> Export
    Jet --> Export
    Saliency --> Export
    Gallery --> Export
```

Important invariants:

1. The baseline receives original 8-bit intensities at native resolution:
   no contrast stretching, resizing, or model normalization.
2. Both methods, when available, receive the same decoded source image.
3. RGB is the internal output convention; convert to OpenCV's BGR only at
   encoding boundaries using the existing writer.
4. Grad-CAM requires gradient computation even with the model in evaluation
   mode. Model weights are frozen; the input requires gradients so only
   activation gradients are computed.
5. The model input is a full-image resize without padding or crop, so the CAM is
   upsampled directly to the native H x W. The manifest records the checkpoint,
   epoch, layer, class selection, transform, threshold, and coloring formulas.
6. A flat CAM normalizes to all zeros, so the pseudocolor and overlay stay
   grayscale; non-finite or wrongly shaped saliency is rejected.

## 5. Run lifecycle diagram

```mermaid
sequenceDiagram
    actor User
    participant CLI
    participant App as Application service
    participant Reader as Input preparation
    participant Method as Selected method adapters
    participant Writer as Result writer

    User->>CLI: Single image or folder, methods, output
    CLI->>App: Validated option structure
    App->>App: Preflight paths, settings, capabilities
    alt Requested method or evaluator unavailable
        App-->>CLI: Explicit error before processing or output creation
        CLI-->>User: Nonzero exit code and actionable message
    else Supported request
        App->>Reader: Discover deterministic source list
        Reader-->>App: Source-relative image identifiers
        loop Each source image
            App->>Reader: Decode unchanged grayscale
            Reader-->>App: Image array
            App->>Method: Process with every selected method
            Method-->>App: Typed results
            App->>Writer: Write images and optional comparison
        end
        alt Every requested operation succeeds
            App->>Writer: Publish completed manifest last
            App-->>CLI: Completed run summary
            CLI-->>User: Output location and zero exit code
        else Processing or export fails
            App-->>CLI: Error with source and stage context
            CLI-->>User: Nonzero exit; partial outputs are incomplete
        end
    end
```

Images are processed by a bounded thread pool (`--workers`, default up to 8).
OpenCV releases the GIL during PNG decoding and encoding, which dominate run time
(profiled: about 50 of 91 ms per 1024×1024 image is PNG encoding). At most
`workers` images are in memory at once, and the manifest is assembled in sorted
input order. Measured on 880 real NIH images: 66.2 s with one worker and 20.6 s
with eight, with byte-identical outputs. A non-thread-safe method serializes its
own preprocessing and inference with a per-run lock; PNG reading and writing
remain parallel. The saliency runner is declared thread-safe and instead locks
only its Grad-CAM call, so coloring also runs in parallel (24 real images on CPU:
28.0 s with one worker, 14.1 s with eight, byte-identical outputs).

## 6. Proposed module layout and contracts

Dataset preparation modules exist under `src\dataImport`, and the run service
(`application.py`) is implemented for Viridis and saliency. Evaluation remains planned.

```text
src\
  main.py                         CLI only
  application.py                  Run lifecycle, request/summary types, file writer
  methods.py                      Method contracts, lightweight registry, Viridis runner
  requirements.txt                Dependencies for a standalone src deployment
  requirements-saliency.txt       Optional torch/torchvision/pillow for saliency
  dataImport\
    _paths.py                     Shared default paths
    dataset_manager.py            Source dispatch and readiness checks
    dataset_download.py           Kaggle download
    dataset_gdrive.py             Drive download and installation
    dataset_extract.py            Safe ZIP extraction
    dataset_build.py              Cohort conversion
    dataset_validate.py           Prepared dataset validation
  baseline\
    baseline.py                   Pure Viridis method functions (no I/O)
  shared_preprocessing\
    __init__.py                   Public discovery and decoding functions
    preprocessing.py              Shared PNG discovery and lossless grayscale decoding
  saliency\
    paths.py                      Torch-free default checkpoint path
    core.py                       Classes, model input transform, ResNet50, checkpoint loading, Grad-CAM
    mapping.py                    Torch-free pseudocolor, Jet overlay, comparison panel
    runner.py                     Application adapter (imported only when selected)
    dataset.py, cnn_model.py      Training data and training/evaluation script
    gradcam.py, run_gradcam.py    Grad-CAM demo scripts
  methods\
    alg1.py                       Empty placeholder
  dataProcessing\
    dataProcessing.py             Placeholder for future processing orchestration
  evaluation\
    metrics.py                    Future metric definitions and calculations
  visualization\
    visualize.py                  Shared galleries and legends
```

Run individual dataset stages as Python modules under `src.dataImport`.

Keep a small explicit method registry, not a dynamic plugin framework. Registry
entries are lightweight specifications; check runtime availability before
constructing a runner, so Viridis-only use never imports the saliency model stack.

| Contract | Fields or behavior |
| --- | --- |
| `DatasetRequest` | Explicit source (`drive` or `kaggle`), source identifier, cache/staging locations, final dataset directory, optional expected digest. |
| `PreparedDataset` | Validated local root and acquisition provenance path; returned only when preparation completes. |
| `RunRequest` | Input path, output directory, selected method IDs, gallery limit, workers, `MethodOptions` (saliency checkpoint). |
| `MethodOutput` | Native-resolution primary RGB array, optional named extra RGB images, optional named numeric arrays, JSON-ready per-image details. |
| `MethodRunner` | Per-run preprocessing/coloring/comparison implementation, settings, thread-safety declaration, and cleanup. |
| `MethodSpec` | Lightweight availability check and deferred runner factory, both given the run's `MethodOptions`. |
| `RunSummary` | Completed manifest path and processed image count; returned only on success. |
| Method capability | Availability plus an actionable reason when unavailable; checked before expensive work. |
| `prepare_dataset(request)` | Selects acquisition route and returns a validated local dataset; no image processing. |
| `run_application(request)` | Processes local inputs; no implicit network acquisition. |

`methods.py` defines `MethodOutput`, `MethodRunner`, and `MethodSpec`. The
Viridis runner wraps the baseline's `prepare_viridis_input`, `colorize_viridis`,
and `render_comparison`; it owns no file I/O. The application owns PNG/NPZ
writing and uses `discover_pngs` and `read_grayscale` from
`shared_preprocessing`. Both methods share unchanged native-resolution input;
resizing and normalization belong only to the model method's own `preprocess`.
Model imports and checkpoint loading happen in the runner factory, after an
availability check and before creating the output directory.

## 7. CLI and output design

Dataset preparation and the `run` command for Viridis and saliency are **implemented**. Repeat
`--method` to select multiple registered methods in one run:

```powershell
# Prepare once: download already prepared cohorts from Google Drive
.\.venv\Scripts\python.exe src\main.py dataset prepare --source drive --drive-url <SHARE_LINK_OR_FILE_ID>

# Alternative: download the full NIH dataset and build the same cohort layout
.\.venv\Scripts\python.exe src\main.py dataset prepare --source kaggle

# Check an existing prepared dataset
.\.venv\Scripts\python.exe src\main.py dataset validate

# Single-image baseline
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\one_per_patient\images\example.png --method viridis --output-dir data\processed\runs\example-viridis

# Recursively process a folder
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\one_per_patient\images --method viridis --gallery-size 10 --output-dir data\processed\runs\batch-viridis

# Both methods in one run (saliency needs requirements-saliency.txt and a checkpoint)
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\bounding_box_images\images --method viridis --method saliency --checkpoint src\saliency\results\checkpoints\best_resnet50.pth --output-dir data\processed\runs\comparison
```

Replace `<SHARE_LINK_OR_FILE_ID>` with the Drive share link (quoted) or its file ID,
or set `MY_DATASET_DRIVE_URL` once. No Google credentials are needed for the selected
sharing mode. The full Kaggle route is an explicit alternative, not an automatic
fallback on Drive failure.

Process a chosen cohort's `images` folder, not the whole dataset root, to keep
cohort identity and annotation lookup unambiguous. Arbitrary local image/folder
input remains supported without requiring a remote download.

Run layout (`metrics.csv` is future only):

```text
data\processed\runs\<run-name>\
  viridis\images\<source-relative-path>.png
  viridis\comparisons\<source-relative-path>.png
  saliency\images\<source-relative-path>.png        [saliency-driven pseudocolor]
  saliency\jet_overlay\<source-relative-path>.png   [Grad-CAM Jet overlay]
  saliency\arrays\<source-relative-path>.npz        [float32 saliency map]
  saliency\comparisons\<source-relative-path>.png
  <method>\images\<source-relative-path>.png
  <method>\<name>\<source-relative-path>.png        [named extra images]
  <method>\arrays\<source-relative-path>.npz        [when the method returns arrays]
  <method>\comparisons\<source-relative-path>.png   [first gallery-size images]
  metrics.csv                                    [when evaluation requested]
  manifest.json                                  [published last on success]
```

Each method owns its comparison panels, so a method-specific legend (the fixed
Viridis 0-255 colorbar) is never attached to another method's output.
Each method also owns its preprocessing: the application decodes each image once
with the shared preprocessing, then calls the method's `preprocess` followed by
`colorize`. Viridis preprocessing only validates the image; the saliency
method's resize and normalization stay inside its own `preprocess`.
Extra image names must be ASCII letters, digits, or `_` and must not be
`images`, `arrays`, or `comparisons`.

Do not create unavailable-method directories or fake metric files. Saliency is
stored as lossless numeric arrays; heatmap PNGs are visualizations, not the
numerical source for evaluation.

Manifest schema version 3 records selected methods and resolved settings,
source-relative image paths and dimensions, per-method output, extra-image,
comparison and array paths and details (saliency: top class, its probability,
and all class probabilities), library versions, timing scope, worker count, and
model provenance. The manifest is written atomically after all exports succeed.
Earlier versions are not retained.

Preserve existing safeguards: input and output cannot overlap; output must be
new or empty; invalid images fail explicitly; no completed manifest on failure.
For single-image input, apply the overlap check against its parent directory.
Publish the final manifest through a temporary file and atomic rename, after
all requested exports succeed. Initial runs are fail-fast, without automatic
resume or silent skipping.

## 8. Evaluation design

Separate **visual comparison** from **quantitative evaluation**. A gallery can
work immediately with grayscale and Viridis; it is not evidence that either
method improves localization or diagnostic performance.

### Initial phase

- Export grayscale/Viridis comparisons and a truthful fixed-intensity legend.
- Validate exact LUT behavior and native-resolution preservation in tests.
- Report image count and measured processing/export time.
- Reject quantitative-evaluation requests explicitly until the evaluator exists.

### Future quantitative phase

- Join annotations by validated image identifiers and finding labels; retain
  multiple boxes, verify coordinates, and evaluate in original-image space.
- Distinguish unannotated images from annotated images with empty target regions.
  Report evaluated, excluded, and unavailable counts with reasons.
- For class-specific Grad-CAM, evaluate against matching finding annotations.
  Define target selection separately for demonstration and controlled evaluation.
- Candidate saliency metrics: fraction of saliency mass inside annotated regions,
  and whether a defined saliency maximum falls inside a matching box.
  Document tie handling and zero-mass behavior before implementation.
- These localization metrics apply to saliency. Fixed Viridis has no saliency
  prediction: mark them not applicable, not zero. To compare both color outputs
  quantitatively, define a shared ROI/background visibility measure first.
- Assess fixed-LUT perceptual properties on its color ramp. Adaptive mapping
  needs image-dependent evaluation; do not assume global luminance monotonicity
  or use grayscale-to-RGB PSNR/SSIM as proof of improved visualization.
- Select metric thresholds and coloring parameters on validation data only;
  use the same held-out inputs for the final comparison. Boxes remain evaluation
  inputs, not runtime coloring inputs.

## 9. Implementation phases and acceptance criteria

| Phase | Deliverable | Acceptance criteria |
| --- | --- | --- |
| 1a: dataset preparation CLI | Drive prepared-ZIP route, existing Kaggle build route, shared validation, cache/provenance handling. | Both sources yield the same cohort contract; failed downloads/extractions never report readiness; existing data is not overwritten; no silent source fallback. |
| 1b: runnable baseline application | Thin run CLI, shared service, single/folder input, deferred method factories, Viridis adapter, lossless array writer, galleries. | Implemented: outputs byte-identical to the original baseline on 880 real images; unavailable methods fail before output creation; prepared datasets can be used offline. |
| 2: evaluation foundation | Annotation parsing, precisely defined shared measures, metric export. | Synthetic cases prove coordinate handling and formulas; missing annotations and unsupported metrics are reported explicitly. |
| 3: content-aware integration | Implemented: gated-Viridis saliency pseudocolor and Jet overlay, checkpoint-backed ResNet50 adapter, Grad-CAM (`layer3[-1]`, top-predicted class), numeric saliency export. Ground-truth class selection is planned as a CLI option. | Both methods use identical source pixels; Grad-CAM matches a manual computation; shapes/ranges and class provenance are verified; no model package is required for Viridis-only runs. |

Focused tests for phase 1a should use tiny synthetic archives and mocked downloads:
both supported ZIP roots, invalid/ambiguous layouts, corrupt or HTML downloads,
unsafe/colliding members, metadata mismatches, interrupted preparation, validated
cache reuse, existing output refusal, explicit source dispatch, and no readiness
record on failure. Do not download the real dataset in automated tests.

Focused tests for phase 1b should cover single-image and nested-folder runs,
stable ordering, exact output pixels, unavailable methods, invalid inputs,
output overlap, existing output refusal, runner cleanup, serialized
non-thread-safe methods, lossless array output, repeated `--method` arguments,
and absence of a completed manifest after a mid-run failure.

Phase 1a is implemented in [main.py](../src/main.py),
[dataset_gdrive.py](../src/dataImport/dataset_gdrive.py), and
[dataset_validate.py](../src/dataImport/dataset_validate.py), with tests in
[test_dataset_gdrive.py](../tests/test_dataset_gdrive.py). The next step is
phase 1b; the content-aware algorithm remains deferred.
