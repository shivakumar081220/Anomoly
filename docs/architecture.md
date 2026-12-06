# Architecture and Dependency Map

This document describes the repository as it exists today. It records
responsibilities and dependencies without proposing file moves that would
break established imports or checkpoint paths.

## Architecture at a glance

```text
Browser (Jinja templates + CSS + vanilla JavaScript)
  -> Flask pages and JSON routes
  -> services (job, media, camera, and live-monitor lifecycle)
  -> shared SQLite connection + storage utilities
  -> core compatibility API
  -> backend.inference
  -> C3D feature extractor + trained anomaly detector
  -> processed video, event clips, scores, and optional Grad-CAM evidence
  -> optional SSDLite object detections and MC3 activity classification

Training / evaluation scripts
  -> feature_extractor.py + data_loader.py
  -> features_loader.py
  -> network/ + utils/
```

Video analysis is run by the existing in-process background worker. Flask
request handlers create or inspect jobs; they do not perform long model
inference inline. The live-monitor manager owns camera worker lifecycles and
uses the same model-loading and scoring implementation.

The web tier and shared utilities have been consolidated, but the trained
pipeline and its expected inputs have not been changed. No checkpoints were
moved.

## Repository layout

```text
.
├── app.py                         # WSGI import of the Flask app factory
├── run.py                         # Canonical Flask development launcher
├── backend/
│   ├── app.py                      # Application factory, blueprints, errors
│   ├── config.py                   # Application, storage, and model settings
│   ├── database.py                 # Shared transactional SQLite connection
│   ├── inference.py                # Existing production inference pipeline
│   ├── explainability.py           # Segment Grad-CAM and frame mapping helpers
│   ├── extensions.py               # Flask extension registry
│   ├── core/                       # Stable inference compatibility exports
│   ├── routes/                     # HTML and JSON request/response handling
│   ├── services/                   # Job, camera, media, and model operations
│   ├── utils/                      # File safety, input validation, logging
│   ├── templates/                  # Jinja2 pages; no inline CSS or JavaScript
│   └── static/
│       ├── css/                    # Shared, page-family, and responsive styles
│       ├── js/                     # Page behavior and API clients
│       └── images/                 # Static image assets
├── network/                        # C3D, detector, and alternate 3D networks
├── utils/                          # Model loading, transforms, callbacks, device
├── data_loader.py                  # Video clip dataset for feature extraction
├── feature_extractor.py            # Clip features and 32-segment feature files
├── features_loader.py              # Detector train/validation feature datasets
├── TrainingAnomalyDetector_public.py
├── generate_ROC.py
├── convert.py
├── AD_live_perdiction.py           # CLI inference entry point (legacy spelling)
├── video_demo.py                   # Optional desktop video demo
├── exps/models/                    # Trained anomaly-detector checkpoint
├── c3d.pickle                      # Pretrained C3D checkpoint
├── dataset/                        # Dataset/sample assets; not a full labeled set
├── storage/                        # Runtime database and generated media
├── tests/                          # Flask, inference, optional-model, clips, and live tests
└── docs/architecture.md            # This architecture and dependency map
```

There is intentionally no `scripts/` package or separate top-level `config/`
package. The training scripts import root-level modules, and `backend/config.py`
is the single application configuration source. Keeping these locations avoids
unnecessary churn in callers and checkpoint workflows.

## Module responsibilities

### Flask application and backend

| Module | Responsibility |
|---|---|
| `backend/app.py` | Creates the Flask app, configures services, registers blueprints, and handles request errors. |
| `backend/config.py` | Resolves model, storage, database, upload, camera, and live-monitor settings from defaults and environment variables. |
| `backend/database.py` | Opens SQLite connections with row mappings, foreign keys, transaction commit/rollback, and guaranteed close. |
| `backend/inference.py` | Validates video, loads/caches models, extracts clips/features, scores segments, classifies, and writes the annotated output. It remains the source of truth for model behavior. |
| `backend/explainability.py` | Computes differentiable segment features, Grad-CAM overlays, segment/frame mapping, and explanation text. |
| `backend/extensions.py` | Holds Flask extensions used by route modules. |
| `backend/core/inference.py` | Compatibility export of production inference functions; used by the inference and model services. |
| `backend/core/anomaly_analysis.py` | Compatibility export for score analysis. Retained for import compatibility. |
| `backend/core/feature_extraction.py` | Compatibility exports for clip extraction and feature segmentation. Retained for import compatibility. |
| `backend/routes/main_routes.py` | Renders overview, dashboard, upload, history, results, about, and live pages. |
| `backend/routes/prediction_routes.py` | Validates analysis requests and optional enrichment flags; serves job status/results. |
| `backend/routes/video_routes.py` | Upload, history, media/clip/XAI delivery, and deletion endpoints. |
| `backend/routes/live_routes.py` | Camera CRUD, monitoring controls/status, event review, and live media endpoints. |
| `backend/routes/system_routes.py` | Health and model/system status endpoints. |
| `backend/routes/responses.py` | Shared JSON API error envelope. |
| `backend/services/video_service.py` | Upload validation, analysis records, job lifecycle, history, and cleanup. |
| `backend/services/inference_service.py` | Background job execution and orchestration of the unchanged detector, clips, explainability, and optional enrichments. |
| `backend/services/output_service.py` | Formats model outputs, scores, and suspicious intervals for API/UI consumption. |
| `backend/services/model_service.py` | Loads and caches model instances and reports model-file status. |
| `backend/services/object_detection_service.py` | Lazily loads optional SSDLite weights, samples anomaly-associated frames in bounded batches, maps detections to source pixels, and re-encodes object overlays. |
| `backend/services/activity_classification_service.py` | Lazily loads optional MC3-18/Kinetics-400 weights and classifies a sample from the highest-scoring suspicious segment; unavailable/low-score results are explicitly unclassified. |
| `backend/services/anomaly_clip_service.py` | Groups anomaly segments and generates padded clips and thumbnails. |
| `backend/services/explainability_service.py` | Generates and reads Grad-CAM artifacts and frame timelines. |
| `backend/services/camera_service.py` | Camera configuration and live-event SQLite persistence, serialization, and credential handling. |
| `backend/services/live_monitor_service.py` | Camera capture workers, model scoring, event persistence, previews, recordings, and shutdown. |
| `backend/utils/file_utils.py` | Resolves storage-relative paths safely and removes scoped media files. |
| `backend/utils/validation.py` | Validates job identifiers and sanitizes upload names. |
| `backend/utils/logger.py` | Configures application logging. |

### Model, training, and evaluation modules

| Module | Responsibility |
|---|---|
| `network/c3d.py` | C3D feature-extractor architecture used by the pretrained checkpoint. |
| `network/anomaly_detector_model.py` | Trained anomaly detector and training objective/loss. |
| `network/TorchUtils.py` | Model wrapper, loading helpers, and backward-compatible device helper export. |
| `network/MFNET.py`, `network/i3d.py` | Alternate feature-extractor architectures supported by feature extraction. |
| `utils/utils.py` | Shared device selection, logging registration, and transform composition. |
| `utils/load_model.py` | Loads C3D, I3D, MFNet, and detector model components. |
| `utils/functional_video.py`, `utils/transforms_video.py`, `utils/image_transforms.py` | Video/image transformations for model input and feature extraction. |
| `utils/callbacks.py` | Training callbacks and TensorBoard reporting. |
| `data_loader.py` | Reads videos and emits temporally sampled clip batches. |
| `feature_extractor.py` | Extracts clip features and writes normalized 32-segment features. |
| `features_loader.py` | Reads training and validation feature annotations. |
| `TrainingAnomalyDetector_public.py` | Existing detector-training command. |
| `generate_ROC.py` | Existing validation and ROC/AUC evaluation command. |
| `convert.py` | Converts C3D weights into the checkpoint format expected by the loader. |
| `AD_live_perdiction.py` | Command-line inference through the production pipeline. The filename spelling is retained to avoid breaking existing invocations. |
| `video_demo.py` | Optional legacy desktop video demo; not the primary UI. |

Training and evaluation require external feature files and annotations that are
not present in full in this checkout. See the README for dataset limitations.

### Frontend pages and assets

All templates extend `base.html`; stylesheets and scripts are separate static
files. Chart.js is loaded by the results page. The home illustration is
explicitly illustrative and is not presented as a live camera feed.

| Page/template | Page script | Responsibility |
|---|---|---|
| `index.html` | `main.js` | Product overview and navigation. |
| `dashboard.html` | `dashboard.js` | Real analysis totals and recent activity. |
| `analyze.html` | `upload.js` | Upload validation, submission, persisted job status, and opt-in object detection controls. |
| `results.html` | `results.js`, `charts.js` | Results, score chart, media, optional activity/object results, clips, and explanation artifacts. |
| `history.html` | `main.js` | Analysis history and delete interaction. |
| `live.html` | `live.js` | Live camera status, preview, and recent alerts. |
| `cameras.html` | `cameras.js` | Camera configuration and management. |
| `events.html` | `events.js` | Live event filtering, review, and evidence playback. |
| `about.html` | `main.js` | System and workflow explanation. |
| `404.html`, `error.html` | `main.js` | Not-found and request-error pages. |
| `base.html` | `main.js`, `camera-api.js` | Shared navigation, static assets, and page shell. |

`camera-api.js` centralizes camera API requests. `style.css` provides shared
design tokens and base components; `dashboard.css` contains page-family
components; `responsive.css` contains viewport/reduced-motion rules; and
`live-monitoring.css` contains camera/event-specific styles.

### Tests

| Test module | Coverage |
|---|---|
| `tests/test_flask_app.py` | App creation, HTTP pages/APIs, upload validation, job lifecycle, history/media cleanup, secure paths, and database rollback. |
| `tests/test_optional_models.py` | Mocked model caching, unavailable weights, batched frame selection, coordinate/timestamp mapping, anomaly alignment, annotation, and classifier result states. |
| `tests/test_inference.py` | Video validation, feature/segment handling, detector scoring/classification, checkpoint loading, conversion, and video encoding. |
| `tests/test_explainability.py` | Segment/frame mapping, Grad-CAM overlays, and explanation artifact generation. |
| `tests/test_anomaly_clips.py` | Event grouping, clip boundaries, FFmpeg output, and audio handling. |
| `tests/test_live_monitoring.py` | Camera security/configuration, worker lifecycle, alert persistence, event media, and live scoring. |

## Python import dependency map

The following is the repository-local import graph. An arrow means the file on
the left imports or directly depends on the file(s) on the right. External
libraries and standard-library imports are omitted. Flask's configured
`*_RUNNER` functions are also described below because dependency injection is
not fully visible in a static import graph.

```text
app.py -> backend/app.py
run.py -> backend/app.py
AD_live_perdiction.py -> backend/inference.py
TrainingAnomalyDetector_public.py -> features_loader.py, network/TorchUtils.py, network/anomaly_detector_model.py, utils/callbacks.py, utils/utils.py
convert.py -> network/c3d.py
feature_extractor.py -> data_loader.py, utils/load_model.py, utils/utils.py
features_loader.py -> feature_extractor.py
generate_ROC.py -> features_loader.py, network/TorchUtils.py, utils/utils.py
video_demo.py -> backend/inference.py, feature_extractor.py, network/TorchUtils.py, network/c3d.py, utils/utils.py

backend/app.py -> backend/config.py, backend/routes/*, backend/services/*, backend/utils/logger.py
backend/inference.py -> backend/config.py, feature_extractor.py, network/TorchUtils.py, network/c3d.py, utils/utils.py
backend/core/inference.py -> backend/inference.py
backend/core/anomaly_analysis.py -> backend/inference.py
backend/core/feature_extraction.py -> backend/inference.py, feature_extractor.py
backend/explainability.py -> utils/utils.py
backend/database.py -> Flask application context

backend/routes/main_routes.py -> backend/services/model_service.py, backend/services/video_service.py
backend/routes/prediction_routes.py -> backend/extensions.py, backend/routes/responses.py, backend/services/inference_service.py, backend/services/video_service.py, backend/utils/validation.py
backend/routes/video_routes.py -> backend/routes/responses.py, backend/services/explainability_service.py, backend/services/video_service.py, backend/utils/file_utils.py, backend/utils/validation.py
backend/routes/live_routes.py -> backend/routes/responses.py, backend/services/camera_service.py, backend/services/live_monitor_service.py, backend/utils/file_utils.py, backend/utils/validation.py
backend/routes/system_routes.py -> backend/services/model_service.py

backend/services/video_service.py -> backend/database.py, backend/inference.py, backend/utils/file_utils.py, backend/utils/validation.py
backend/services/inference_service.py -> backend/core/inference.py, backend/services/output_service.py, backend/services/video_service.py, backend/services/object_detection_service.py, backend/services/activity_classification_service.py, backend/utils/file_utils.py
backend/services/object_detection_service.py -> backend/inference.py, utils/utils.py, torchvision detection model API (optional weights loaded lazily)
backend/services/activity_classification_service.py -> backend/inference.py, utils/utils.py, torchvision video model API (optional weights loaded lazily)
backend/services/model_service.py -> backend/core/inference.py
backend/services/anomaly_clip_service.py -> backend/inference.py
backend/services/explainability_service.py -> backend/explainability.py, backend/inference.py
backend/services/camera_service.py -> backend/database.py, backend/utils/file_utils.py
backend/services/live_monitor_service.py -> backend/explainability.py, backend/inference.py, backend/services/camera_service.py, backend/services/model_service.py, backend/utils/file_utils.py
backend/utils/validation.py -> backend/inference.py

network/TorchUtils.py -> network/anomaly_detector_model.py, utils/utils.py
utils/load_model.py -> network/MFNET.py, network/TorchUtils.py, network/c3d.py, network/i3d.py
utils/utils.py -> utils/transforms_video.py
utils/transforms_video.py -> utils/functional_video.py
```

Tests depend on the production modules they exercise:

```text
test_flask_app.py -> app.py, backend/app.py, backend/config.py, backend/database.py, backend/services/video_service.py, backend/utils/file_utils.py
test_optional_models.py -> backend/services/object_detection_service.py, backend/services/activity_classification_service.py, backend/inference.py
test_inference.py -> backend/inference.py, convert.py, data_loader.py, feature_extractor.py, features_loader.py, generate_ROC.py, network/TorchUtils.py, network/anomaly_detector_model.py, video_demo.py
test_explainability.py -> backend/explainability.py, backend/inference.py, backend/services/explainability_service.py, feature_extractor.py
test_anomaly_clips.py -> backend/inference.py, backend/services/anomaly_clip_service.py
test_live_monitoring.py -> backend/app.py, backend/config.py, backend/inference.py, backend/services/camera_service.py, backend/services/live_monitor_service.py, backend/utils/file_utils.py
```

### Runtime call and configuration flow

`backend/app.py` supplies the model loader, inference runner, clip generator,
explanation generator, and optional enrichment runners to application
configuration. The prediction route validates per-job opt-in flags and creates
jobs through `video_service`; the background worker in `inference_service`
first runs the existing C3D/detector path, then invokes activity classification
and requested object detection. The object service samples/batches selected
frames and re-encodes the existing processed video only when anomaly-associated
objects were found. Clip and Grad-CAM runners remain separate optional stages.
Video and camera services both use `backend.database.connect`, while all
storage access is rooted in the configured storage directory and resolved by
`backend.utils.file_utils`.

The browser-to-server flow is:

```text
upload.js -> /api/videos/upload -> /api/videos/analyze -> /api/videos/status/*
  -> inference_service -> unchanged C3D/detector result
  -> optional activity classifier and explicitly requested object detector
  -> shared processed-video annotation and optional clips/Grad-CAM
results.js -> /api/videos/status/*, /api/videos/result/*, media/XAI routes
dashboard.html -> server-rendered analysis summary
dashboard.js -> /api/system/status
camera-api.js -> /api/cameras and /api/live/* -> cameras.js, live.js, events.js
```

The specific media and live-event routes are generated by the route modules;
the Jinja templates expose their URLs as data attributes where appropriate.

## Configuration and model/storage paths

`backend/config.py` owns application defaults and environment-backed settings.
`backend/inference.py` reads its default C3D and detector paths and upload-size
limit from `Config`; services use the active Flask configuration rather than
reconstructing paths.

Important settings include:

- `C3D_WEIGHTS_PATH`, `ANOMALY_DETECTOR_PATH`
- `OBJECT_DETECTION_WEIGHTS_PATH`, `OBJECT_DETECTION_CONFIDENCE_THRESHOLD`,
  `OBJECT_DETECTION_IOU_THRESHOLD`, `OBJECT_DETECTION_SAMPLE_FPS`,
  `OBJECT_DETECTION_BATCH_SIZE`
- `ACTIVITY_CLASSIFIER_WEIGHTS_PATH`,
  `ACTIVITY_CLASSIFIER_MIN_CONFIDENCE`
- `VIDEO_STORAGE_DIR`, `VIDEO_DATABASE_PATH`
- `FLASK_SECRET_KEY`, `FLASK_HOST`, `FLASK_PORT`, `FLASK_DEBUG`
- `CAMERA_CREDENTIALS_KEY`, `CAMERA_API_KEY`, `MAX_CONCURRENT_CAMERAS`
- `LIVE_*` camera cadence, alert, recording, preview, and timeout settings
- `ANOMALY_CLIP_*` generation settings

Defaults point to the existing `c3d.pickle`, `exps/models/epoch_80000.pt`, and
`storage/`. Runtime directories are initialized by services. Use only trusted
model/checkpoint assets.

The optional SSDLite and MC3-18 weight files are not included and are never
downloaded by a request handler or test. If configured, SSDLite returns COCO
object categories and source-frame bounding boxes; MC3-18 returns one of its
Kinetics-400 action labels or an explicit unclassified status. These scores
are not calibrated probabilities. The existing detector-training loader
constructs only binary normal/abnormal labels (normal examples are recognized
from paths containing `Normal`); category-named dataset directories do not
make the trained anomaly detector activity-specific. Optional result data is
stored in the existing result JSON field; no SQLite migration or video binary
storage is introduced.

## Verified consolidation and compatibility decisions

### Old-to-new mapping

No retained source module was relocated or renamed in this organizational pass.
The verified consolidations and removals are:

| Old location or implementation | New location / outcome |
|---|---|
| `backend/services/video_service.py::_connect` | Consolidated into `backend/database.py::connect`. |
| `backend/services/camera_service.py::_connect` | Consolidated into `backend/database.py::connect`. |
| Repeated route/app `_error` response builders | Consolidated into `backend/routes/responses.py::api_error`. |
| `network/TorchUtils.py::get_torch_device` implementation | Single implementation in `utils/utils.py`; `network/TorchUtils.py` continues to re-export it. |
| Duplicate model/storage/upload defaults | `backend/config.py`; `backend/inference.py` reads the centralized defaults. |
| `backend/services/preprocessing_service.py` | Removed; upload validation calls `backend.inference.validate_video` directly. |
| `backend/utils/video_utils.py` | Removed; it was a pass-through to the same validation function. |
| `start.py` | Removed in the previous UI/startup pass; `run.py` is the canonical launcher. |
| `tests/test_start.py` | Removed with the duplicate launcher; Flask startup is covered by `tests/test_flask_app.py`. |

All other Python modules, templates, CSS, JavaScript, tests, and model assets
remain at their existing paths. The tables above document their current
responsibilities and dependencies.

- The independent SQLite transaction/connection implementations in video and
  camera persistence are consolidated in `backend/database.py`. Foreign-key
  enforcement is retained, and failed transactions roll back.
- Repeated JSON API error envelopes are centralized in
  `backend/routes/responses.py`.
- Torch device selection has one implementation in `utils/utils.py`;
  `network/TorchUtils.py` retains the historical import surface.
- Inference model paths and video-size defaults come from `backend/config.py`.
- The pass-through `backend/services/preprocessing_service.py` and
  `backend/utils/video_utils.py` modules were removed after confirming their
  callers could import the underlying `backend.inference.validate_video`
  function directly.
- The previous UI replacement removed `start.py` and its dedicated tests after
  consolidating application startup on `run.py`.
- The `backend/core/` exports are retained as compatibility adapters. They are
  not extra implementations of inference logic.
- Existing training, evaluation, and inference scripts remain at their
  established root paths. No trained weights, datasets, or model behavior were
  changed as part of this organizational pass.

## Remaining boundaries and technical debt

- Several cohesive modules are large, especially
  `backend/services/live_monitor_service.py`, `camera_service.py`,
  `backend/routes/live_routes.py`, and `backend/inference.py`. Splitting their
  stateful workflows without a clear boundary would increase risk; make future
  extractions with focused tests.
- Training and evaluation scripts use legacy root-level module imports and
  include some older formatting conventions.
- The background queue is process-local and does not resume jobs after a
  server restart.
- The repository does not include the complete feature/annotation dataset for
  reproducible training or ROC evaluation, and physical camera hardware was
  not available for verification.
