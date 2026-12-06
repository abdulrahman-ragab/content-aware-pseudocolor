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
| [Baseline](../src/baseline/baseline.py) | Implements grayscale loading, fixed Viridis, PNG saving, comparison panels, batch processing, and its own CLI. | Reuse its functions; preserve the existing CLI and pixel behavior. |
| [Main entry point](../src/main.py) | `dataset prepare` (Drive or Kaggle) and `dataset validate` subcommands. | Add the `run` subcommand here; keep it a thin argument-parsing layer. |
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
  decoding. Keep original pixels distinct from future model-specific inputs.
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

    Original -.-> Prepare["Future model-only resize and normalization"]
    Prepare -.-> Model["Future ResNet50 checkpoint"]
    Model -.-> CAM["Grad-CAM for an explicit target finding"]
    CAM -.-> Align["Align to original coordinates and normalize"]
    Align -.-> Saliency["Float32 saliency: H x W, range 0 to 1"]
    Original -.-> Map["Future coloring formula: not yet defined"]
    Saliency -.-> Map
    Map -.-> Adaptive["RGB content-aware result: H x W x 3"]

    Original --> Gallery["Labeled comparison gallery"]
    Base --> Gallery
    Saliency -.-> Gallery
    Adaptive -.-> Gallery
    Base --> Export["Lossless PNGs and manifest"]
    Adaptive -.-> Export
    Gallery --> Export
```

Important invariants:

1. The baseline receives original 8-bit intensities at native resolution:
   no contrast stretching, resizing, or model normalization.
2. Both methods, when available, receive the same decoded source image.
3. RGB is the internal output convention; convert to OpenCV's BGR only at
   encoding boundaries using the existing writer.
4. Future Grad-CAM requires gradient computation even with the model in evaluation
   mode. Do not wrap the entire content-aware path in inference-only execution.
5. Record any future resize, padding, crop, target finding, checkpoint identity,
   saliency normalization, and coloring settings. Map saliency back correctly
   rather than assuming every transform is a simple resize.
6. Flat or non-finite saliency needs an explicit documented policy; it must not
   become an invented successful heatmap.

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

Use sequential, one-image-at-a-time execution initially. This bounds memory
relative to cohort size and gives deterministic output ordering. Do not promise
latency or throughput before measuring representative runs.

## 6. Proposed module layout and contracts

Dataset preparation modules already exist under `src\dataImport`. Image
processing orchestration and the other contracts below remain planned.

```text
src\
  main.py                         CLI only
  application.py                  Run service and shared request/result types
  requirements.txt                Dependencies for a standalone src deployment
  dataImport\
    _paths.py                     Shared default paths
    dataset_manager.py            Source dispatch and readiness checks
    dataset_download.py           Kaggle download
    dataset_gdrive.py             Drive download and installation
    dataset_extract.py            Safe ZIP extraction
    dataset_build.py              Cohort conversion
    dataset_validate.py           Prepared dataset validation
  baseline\
    baseline.py                   Existing algorithm and legacy CLI retained
  methods\
    alg1.py                       Future content-aware implementation
  dataProcessing\
    dataProcessing.py             Discovery and shared input preparation
  evaluation\
    metrics.py                    Future metric definitions and calculations
  visualization\
    visualize.py                  Shared galleries and legends
```

Run individual dataset stages as Python modules under `src.dataImport`.

Start with a small explicit method table, not a dynamic plugin framework.
Keep the initial types in the application module; split them only if actual
dependencies justify it.

| Contract | Fields or behavior |
| --- | --- |
| `DatasetRequest` | Explicit source (`drive` or `kaggle`), source identifier, cache/staging locations, final dataset directory, optional expected digest. |
| `PreparedDataset` | Validated local root and acquisition provenance path; returned only when preparation completes. |
| `RunRequest` | Input path, output directory, selected method IDs, gallery limit, optional evaluation request. |
| `MethodResult` | Method ID, native-resolution RGB array, optional saliency, method-specific provenance. |
| `RunSummary` | Completed manifest path and processed image count; returned only on success. |
| Method capability | Availability plus an actionable reason when unavailable; checked before expensive work. |
| `prepare_dataset(request)` | Selects acquisition route and returns a validated local dataset; no image processing. |
| `run_application(request)` | Processes local inputs; no implicit network acquisition. |

Reuse `apply_viridis`, `read_grayscale`, and `save_rgb`. If the shared decoder and
writer are later moved to the data-processing module, retain compatible imports
in the baseline module and rerun its existing tests. Do not duplicate these
helpers or execute the baseline CLI as a subprocess.

## 7. CLI and output design

Dataset preparation is **implemented**; `run` commands are proposed and **not runnable yet**:

```powershell
# Prepare once: download already prepared cohorts from Google Drive
.\.venv\Scripts\python.exe src\main.py dataset prepare --source drive --drive-url <SHARE_LINK_OR_FILE_ID>

# Alternative: download the full NIH dataset and build the same cohort layout
.\.venv\Scripts\python.exe src\main.py dataset prepare --source kaggle

# Check an existing prepared dataset
.\.venv\Scripts\python.exe src\main.py dataset validate

# Initial phase: single-image baseline
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\one_per_patient\images\example.png --method viridis --output-dir data\processed\runs\example-viridis

# Initial phase: recursively process a folder
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\one_per_patient\images --method viridis --gallery-size 10 --output-dir data\processed\runs\batch-viridis

# Future phase only: compare both implemented methods
.\.venv\Scripts\python.exe src\main.py run --input data\my_dataset\bounding_box_images\images --method both --output-dir data\processed\runs\comparison
```

Replace `<SHARE_LINK_OR_FILE_ID>` with the Drive share link (quoted) or its file ID,
or set `MY_DATASET_DRIVE_URL` once. No Google credentials are needed for the selected
sharing mode. The full Kaggle route is an explicit alternative, not an automatic
fallback on Drive failure.

Process a chosen cohort's `images` folder, not the whole dataset root, to keep
cohort identity and annotation lookup unambiguous. Arbitrary local image/folder
input remains supported without requiring a remote download.

Suggested run layout:

```text
data\processed\runs\<run-name>\
  viridis\images\<source-relative-path>.png
  content-aware\images\<source-relative-path>.png   [future only]
  content-aware\saliency\<source-relative-path>.npy [future only]
  comparisons\<source-relative-path>.png
  metrics.csv                                    [when evaluation requested]
  manifest.json                                  [published last on success]
```

Do not create unavailable-method directories or fake metric files. Store future
saliency as lossless numeric arrays; heatmap PNGs are visualizations, not the
numerical source for evaluation.

The manifest should record a schema version, selected methods, resolved settings,
source-relative image paths and dimensions, output paths, library versions,
timing scope, and any model/evaluation provenance. Keep the legacy baseline
manifest format unchanged; the new application's format is separate.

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
| 1b: runnable baseline application | Thin run CLI, shared service, single/folder input, Viridis adapter, output writer, galleries. | Existing baseline CLI/tests still pass; application outputs match the LUT exactly; unavailable methods fail before output creation; prepared datasets can be used offline. |
| 2: evaluation foundation | Annotation parsing, precisely defined shared measures, metric export. | Synthetic cases prove coordinate handling and formulas; missing annotations and unsupported metrics are reported explicitly. |
| 3: content-aware integration, later | Implemented coloring formula, checkpoint-backed model adapter, Grad-CAM, numeric saliency export. | Both methods use identical source pixels; shapes/ranges and class provenance are verified; no model package is required for Viridis-only runs. |

Focused tests for phase 1a should use tiny synthetic archives and mocked downloads:
both supported ZIP roots, invalid/ambiguous layouts, corrupt or HTML downloads,
unsafe/colliding members, metadata mismatches, interrupted preparation, validated
cache reuse, existing output refusal, explicit source dispatch, and no readiness
record on failure. Do not download the real dataset in automated tests.

Focused tests for phase 1b should cover single-image and nested-folder runs,
stable ordering, exact output pixels, unavailable `both` and `content-aware`
requests, invalid inputs, output overlap, existing output refusal, and absence
of a completed manifest after a mid-run failure.

Phase 1a is implemented in [main.py](../src/main.py),
[dataset_gdrive.py](../src/dataImport/dataset_gdrive.py), and
[dataset_validate.py](../src/dataImport/dataset_validate.py), with tests in
[test_dataset_gdrive.py](../tests/test_dataset_gdrive.py). The next step is
phase 1b; the content-aware algorithm remains deferred.
