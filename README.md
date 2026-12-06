# Video Anomaly Detection by Amplifying Abnormal Events

This repository implements video anomaly detection using a pretrained C3D
feature extractor and a trained segment-level anomaly detector. It includes a
Flask web application with HTML, CSS, vanilla JavaScript, and Chart.js; a
command-line inference entry point; an optional PyQt video demo; and scripts
for feature extraction, training, and ROC evaluation.

The Flask application reuses the established inference pipeline in
`backend/inference.py`; it does not train a new model or substitute a different
detector.

## Problem and objectives

Long surveillance videos are difficult to review frame by frame. This project
scores temporal video segments and highlights intervals whose model scores
meet the pipeline's anomaly criteria.

Project objectives:

- Extract spatiotemporal features from video clips with C3D.
- Apply the existing trained anomaly detector to 32 temporal segments.
- Generate an annotated MP4 and expose the model scores and classification.
- Provide one web interface and reusable training/evaluation scripts.

This is a research/demo application, not a certified security product. Model
predictions must be reviewed in context.

## Features and implementation status

| Area | Status |
|---|---|
| Flask upload, validation, background analysis, result/history pages, and media APIs | Implemented; upload and real-model workflow tested locally |
| Optional explainability timeline and C3D Grad-CAM evidence | Implemented; synthetic attribution and API tests pass; real-model visual quality has not been evaluated |
| Optional object detection and activity classification | Real local SSDLite/MC3-18 weights loaded and exercised through Flask on CPU; output labels have no sample ground truth |
| Live and multi-camera monitoring | Flask camera APIs/dashboard use the shared C3D/detector pair; automated tests cover camera workers; physical CCTV/RTSP hardware is unverified |
| Responsive web UI | Flask templates, separate CSS/JavaScript assets, HTML video, and Chart.js |
| CLI inference | Implemented; invokes the same production pipeline |
| PyQt video demo | Present as an optional interface; interactive GUI behavior is not fully automated |
| C3D feature extraction | Implemented for C3D, I3D, and MFNet options; dataset-scale extraction was not verified |
| Detector training and ROC evaluation | Scripts and synthetic smoke tests exist; real dataset evaluation is unavailable in this checkout |
| CUDA inference | Supported by device selection in code, but not tested here because CUDA was unavailable |

No benchmark accuracy is claimed. The included sample video has no verified
ground-truth label.

## How detection works

1. The input video is checked for an allowed extension, file size, decodability,
   FPS, dimensions, and frame count.
2. OpenCV reads the video incrementally. Inference forms 16-frame clips and
   pads the final short clip with its last decoded frame.
3. C3D extracts a 4,096-dimensional feature for each clip.
4. Clip features are converted to 32 temporal segment features and passed to
   the existing anomaly detector. The detector produces one sigmoid score per
   segment.
5. The production pipeline smooths the scores and computes a bounded,
   data-dependent threshold. It uses hysteresis and minimum duration/area
   criteria for video-level classification.
6. Scores are mapped back over the video timeline. OpenCV creates the
   highlighted intermediate video and FFmpeg encodes the output MP4. Source
   audio is retained where available; the bundled alarm is mixed for abnormal
   classifications.
7. When requested, optional XAI replays and verifies the scores, calculates
   Grad-CAM for selected suspicious segments, and stores a frame timeline.

The current threshold settings are in `backend/inference.py`: the entry
threshold is clipped to 0.030–0.050, and anomaly classification also depends
on consecutive-score and anomalous-area requirements. These values are
implementation heuristics, not calibrated probabilities or validated
operating characteristics.

## Architecture and workflow

For folder/module ownership, the repository-local import graph, frontend
asset-to-page mapping, configuration ownership, and verified consolidation
decisions, see [docs/architecture.md](docs/architecture.md).

### Flask request flow

```text
Browser
  -> Flask pages and JSON routes (backend/routes/)
  -> signed user session + CSRF validation
  -> secure upload + OpenCV validation
  -> owner-scoped SQLite job metadata and per-user file references
  -> single in-process background worker
  -> backend.inference.full_video_pipeline
  -> existing C3D + anomaly detector
  -> processed MP4 + scores/threshold/intervals
  -> owner-checked results page, chart, original/output video
```

The worker reports persistent lifecycle states (`uploaded`, `queued`,
`processing`, `completed`, `failed`); it does not invent percentage progress.
The model loader caches weights for reuse in the process. A server restart
does not resume queued jobs.

### Repository structure

```text
.
├── backend/
│   ├── app.py                 # Flask app factory
│   ├── config.py              # Model, storage, and upload configuration
│   ├── inference.py           # Shared production video inference pipeline
│   ├── core/                  # Adapters to the existing model pipeline
│   ├── routes/                # HTML, auth, video, prediction, and system routes
│   ├── services/              # Auth, inference, XAI, clips, camera/event storage, live workers
│   ├── static/                # CSS and JavaScript frontend
│   ├── templates/             # Flask pages
│   └── utils/                 # Validation, storage paths, logging, video metadata
├── network/                   # C3D, anomaly detector, and alternate architectures
├── utils/                     # Shared transforms/device/model utilities
├── exps/models/               # Trained anomaly-detector checkpoints
├── dataset/                   # Present video assets; not a complete train/eval set
├── storage/                   # Per-user uploads/results, temp files, SQLite
├── tests/                     # Inference, Flask, XAI, and clip extraction tests
├── training/                  # Metadata-only Kaggle inventory and explicit file cache tools
├── app.py                     # Preserved legacy Streamlit interface
├── AD_live_perdiction.py      # CLI inference entry point
├── feature_extractor.py       # Video feature extraction
├── TrainingAnomalyDetector_public.py
├── generate_ROC.py            # ROC/AUC evaluation
├── convert.py                  # C3D checkpoint conversion utility
├── c3d.pickle                  # Pretrained C3D weights
├── requirements.txt
├── requirements-dev.txt
├── requirements-datasets.txt  # Optional KaggleHub downloader
├── requirements-gui.txt
├── environment.yml
└── run.py                      # Flask development-server entry point
```

The Flask web application is the primary interface and starts with
`python run.py`. The original Streamlit script remains in `app.py` as a
separate legacy entry point; its workflow with the authenticated Flask APIs
has not been revalidated.

Existing model and training files remain in their original locations to
preserve their imports and checkpoint compatibility.

## Technologies

- Python 3.10
- PyTorch and torchvision
- OpenCV, NumPy, SciPy, Pillow, and imageio
- FFmpeg (system executable or the `imageio-ffmpeg` fallback)
- Flask and SQLite
- Matplotlib for evaluation plots and the optional desktop interface
- Chart.js for the Flask results chart
- PyQt5 for the optional desktop interface
- pytest for automated tests

Exact Python package pins are in `requirements.txt`; additional test and GUI
dependencies are listed in `requirements-dev.txt` and
`requirements-gui.txt`.

## Prerequisites and environment setup

Python 3.10 is the project's declared environment (`environment.yml`) and is
required by the pinned PyTorch/torchvision versions. You also need the model
files listed below. A system FFmpeg installation is recommended; the
`imageio-ffmpeg` dependency provides a fallback for encoding.

### Windows (PowerShell)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the Conda environment, `environment.yml` installs FFmpeg. For a `venv`,
install a Windows FFmpeg build, add its `bin` directory to `PATH`, reopen
PowerShell, and verify it with `ffmpeg -version`. The bundled
`imageio-ffmpeg` package is a fallback for encoding when a system executable
is unavailable.

Alternatively, create the declared Conda environment:

```powershell
conda env create -f environment.yml
conda activate video-anomaly
```

### Linux

The project has not been validated on Linux in this audit. For a Python 3.10
environment, the equivalent virtual-environment setup is:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a compatible FFmpeg package through the system package manager if
needed. CUDA availability depends on the installed PyTorch build and hardware;
the checked-in pins do not certify a particular CUDA configuration.

## Model files

The following trusted assets are present at the default paths:

| File | Purpose |
|---|---|
| `c3d.pickle` | Pretrained C3D feature extractor weights |
| `exps/models/epoch_80000.pt` | Trained anomaly-detector checkpoint used by default |
| `backend/rename.wav` | Alarm audio mixed into abnormal output when applicable |

For alternate weights, set `C3D_WEIGHTS_PATH` and/or
`ANOMALY_DETECTOR_PATH` before starting the process. Only load trusted
PyTorch checkpoints and pickle files; deserialization of untrusted assets can
execute code. The web status endpoint checks whether files exist; model
compatibility is checked when inference loads them.

### Optional object detection and activity classification

These are independent enrichment stages; they never replace or feed back into
the C3D anomaly detector. The detector still determines the existing
normal/abnormal result and 32 segment scores.

| Capability | Model and labels | Default weights path | Default behavior |
|---|---|---|---|
| Object detection | Torchvision SSDLite320 MobileNetV3-Large, COCO categories | `models/object_detection/ssdlite320_mobilenet_v3_large_coco.pth` | Disabled unless requested on the upload page |
| Activity classification | Torchvision MC3-18, Kinetics-400 action labels | `models/activity/mc3_18_kinetics400.pth` | Optional; returns unclassified when weights are missing or the model score is below threshold |

No optional weights are included or downloaded by the application or ordinary
tests. To explicitly fetch the official Torchvision weight state dictionaries
with the installed, pinned Torchvision version, run these from the repository
root:

```powershell
New-Item -ItemType Directory -Force models\object_detection, models\activity | Out-Null
python -c "from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights as W; import torch; torch.save(W.COCO_V1.get_state_dict(progress=True, check_hash=True), r'models\object_detection\ssdlite320_mobilenet_v3_large_coco.pth')"
python -c "from torchvision.models.video import MC3_18_Weights as W; import torch; torch.save(W.KINETICS400_V1.get_state_dict(progress=True, check_hash=True), r'models\activity\mc3_18_kinetics400.pth')"
```

These downloads require internet access; after they are saved, inference can
run locally/offline. They are separate from the anomaly checkpoints and should
not be redistributed by this project. Torchvision explicitly notes that its
pretrained weights may have terms derived from their training datasets and
that users must determine permission for their use case. Review the
[Torchvision pretrained-weight terms](https://pytorch.org/vision/0.14/models.html),
[COCO terms of use](https://cocodataset.org/#termsofuse), and
[Kinetics dataset information](https://github.com/cvdfoundation/kinetics-dataset)
before use or redistribution. COCO annotations and source images can have
different rights; Kinetics provides links to third-party videos rather than a
blanket license for each source video. The code uses the existing
Torch/Torchvision dependencies and does not add another package.

Set `OBJECT_DETECTION_WEIGHTS_PATH` and
`ACTIVITY_CLASSIFIER_WEIGHTS_PATH` to use alternate local state dictionaries.
Object detection runs only when explicitly selected. It samples anomaly-
associated frames at `OBJECT_DETECTION_SAMPLE_FPS`; **Process every frame**
overrides that sampling and can be substantially slower. SSDLite is invoked in
small bounded batches controlled by `OBJECT_DETECTION_BATCH_SIZE`. Bounding
boxes are mapped to source-frame pixels and are burned into the processed
video only for frames overlapping suspicious model segments. In all-frame
mode, detections outside those segments remain in the result list but are not
drawn on the video. A box means only that the object detector found an object
at that time; it does not identify the cause or location of an anomaly.

For activity classification, the service chooses the highest-scoring
above-threshold segment from an abnormal result and classifies a 16-frame
sample from that segment against MC3-18's published Kinetics-400 labels. This
is a generic action-recognition model, not an anomaly, crime, or intent
classifier. Its softmax score is an uncalibrated model score, not a probability
that an activity occurred. A score below `ACTIVITY_CLASSIFIER_MIN_CONFIDENCE`,
missing weights, or a runtime error yields an explicit `unclassified` result.
Neither optional service changes anomaly scores, thresholds, or classification.

## Dataset and configuration

The repository includes a `dataset/` tree and sample videos, but does **not**
include an extracted `features/` directory, `Train_Annotation.txt`, or
`Test_Annotation.txt`. A full training run and labeled ROC/accuracy evaluation
therefore cannot be reproduced from the checked-in assets alone.

The training feature loader expects 4,096-dimensional feature files and both
normal and anomalous examples. It identifies normal examples from feature
paths containing `Normal`; annotation rows must reference existing feature
paths. The validation loader expects a video feature path, a positive frame
count, and four anomaly interval frame boundaries in its expected row format.
See `features_loader.py` before preparing external annotations.

Flask settings:

| Environment variable | Default | Effect |
|---|---|---|
| `C3D_WEIGHTS_PATH` | `<repo>/c3d.pickle` | C3D weights path |
| `ANOMALY_DETECTOR_PATH` | `<repo>/exps/models/epoch_80000.pt` | Detector checkpoint |
| `APP_ENV` | `development` | Use `production` to require a signing key, secure cookies, and disable debug mode |
| `FLASK_SECRET_KEY` | unset | Required in production; development uses an ephemeral key if unset |
| `SESSION_LIFETIME_SECONDS` | `28800` | Permanent session lifetime in seconds |
| `SESSION_COOKIE_SECURE` | false in development, true in production | Production always forces secure session cookies |
| `AUTH_REGISTER_MAX_ATTEMPTS` / `AUTH_REGISTER_WINDOW_SECONDS` | `5` / `3600` | Registration attempts per client IP and window |
| `AUTH_LOGIN_IP_MAX_ATTEMPTS` / `AUTH_LOGIN_IP_WINDOW_SECONDS` | `20` / `900` | Login attempts per client IP and window |
| `AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS` / `AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS` | `10` / `900` | Login attempts per normalized email and window |
| `VIDEO_STORAGE_DIR` | `<repo>/storage` | Root for uploads, processed output, temp files, and default DB |
| `VIDEO_DATABASE_PATH` | `<storage>/history.sqlite3` | SQLite database path |
| `ANOMALY_CLIP_MERGE_TOLERANCE_SECONDS` | `0.5` | Maximum gap between above-threshold model segments to merge |
| `ANOMALY_CLIP_MINIMUM_DURATION_SECONDS` | `1.0` | Drop shorter segment-level events |
| `ANOMALY_CLIP_PADDING_SECONDS` | `3.0` | Seconds added before and after each event, clamped to video bounds |
| `ANOMALY_CLIP_VIDEO_CRF` | `18` | H.264 quality setting for extracted clips (0–51) |
| `TEMPORAL_LOCALIZATION_MERGE_TOLERANCE_SECONDS` | `0.5` | Merge nearby above-threshold model-segment runs for incident localization |
| `TEMPORAL_LOCALIZATION_MINIMUM_DURATION_SECONDS` | `0` | Optional minimum localized interval duration in seconds |
| `TEMPORAL_EVIDENCE_MAX_FRAMES` | `12` | Maximum representative source frames saved per analysis (1–64) |
| `TEMPORAL_EVIDENCE_JPEG_QUALITY` | `88` | JPEG quality for sampled evidence frames (1–100) |
| `OBJECT_DETECTION_WEIGHTS_PATH` | `<repo>/models/object_detection/ssdlite320_mobilenet_v3_large_coco.pth` | Optional SSDLite state dictionary |
| `OBJECT_DETECTION_CONFIDENCE_THRESHOLD` | `0.5` | Minimum object detector score |
| `OBJECT_DETECTION_IOU_THRESHOLD` | `0.5` | SSDLite non-maximum-suppression IoU threshold |
| `OBJECT_DETECTION_SAMPLE_FPS` | `1` | Maximum sampling cadence inside anomaly-associated segments |
| `OBJECT_DETECTION_BATCH_SIZE` | `2` | Bounded number of frames sent to the detector per call |
| `ACTIVITY_CLASSIFIER_WEIGHTS_PATH` | `<repo>/models/activity/mc3_18_kinetics400.pth` | Optional MC3-18 state dictionary |
| `ACTIVITY_CLASSIFIER_MIN_CONFIDENCE` | `0.5` | Minimum uncalibrated top-class score for returning a label |
| `CAMERA_CREDENTIALS_KEY` | unset | Required Fernet key before saving camera credentials or stream URLs with query tokens |
| `MAX_CONCURRENT_CAMERAS` | `2` | Maximum simultaneously monitored cameras for this process (1–16) |
| `LIVE_DEFAULT_SAMPLING_FPS` | `2` | Default detector scoring cadence per camera; this is not camera capture FPS |
| `LIVE_DEFAULT_THRESHOLD` | `0.05` | Initial raw model-score threshold; tune and validate for the deployment |
| `LIVE_FEATURE_WINDOW` | `8` | Rolling C3D feature descriptors averaged before live scoring |
| `LIVE_SCORE_SMOOTHING_WINDOW` | `3` | Number of live scores averaged for status transitions |
| `LIVE_ALERT_PERSISTENCE` | `3` | Consecutive threshold samples required to open/close an event |
| `LIVE_ALERT_COOLDOWN_SECONDS` | `30` | Minimum delay before a new alert event can start |
| `LIVE_PRE_EVENT_SECONDS` / `LIVE_POST_EVENT_SECONDS` | `3` / `3` | Event recording buffer before/after alert; each camera may override |
| `LIVE_RECORDING_FPS` / `LIVE_PREVIEW_FPS` | `10` / `5` | Capped recording and MJPEG preview frame rates |
| `LIVE_CONTINUOUS_MAX_SEGMENTS` | `12` | Maximum retained continuous recording segments per camera |
| `LIVE_CONTINUOUS_SEGMENT_SECONDS` | `300` | Duration of each continuous recording segment |
| `LIVE_XAI_ENABLED` | `false` | Enable best-effort live C3D feature Grad-CAM evidence |
| `LIVE_STREAM_MAX_WIDTH` / `LIVE_STREAM_MAX_HEIGHT` | `640` / `360` | Maximum captured frame dimensions used by workers |
| `FLASK_HOST` | `127.0.0.1` | Flask bind address |
| `FLASK_PORT` | `5000` | Flask port |
| `FLASK_DEBUG` | unset/false | Set to `true` only for local development |
| `LOG_LEVEL` | `INFO` | Python logging level |

The upload limit is 200 MiB. Runtime files are stored outside SQLite. New jobs
and live camera artifacts are stored beneath `storage/users/<user_uuid>/`;
history records contain owner IDs and relative file references.

## Run the application

From the repository root:

```powershell
$env:FLASK_SECRET_KEY = python -c "import secrets; print(secrets.token_urlsafe(48))"
$env:APP_ENV = "development"
python run.py
```

Open `http://127.0.0.1:5000`, create an account, and sign in. The app binds to
loopback by default and is a development server, not a production WSGI
deployment. For development, an unset secret is generated randomly at startup,
so sessions end when the process restarts.

### Accounts, migration, and deployment security

- Register at `/register`, sign in at `/login`, and sign out using the
  workspace navigation. Passwords are stored as Werkzeug scrypt hashes.
  Passwords must be 12–128 characters and use at least two character types.
- Flask signed-cookie sessions are HTTP-only, `SameSite=Strict`, and expire
  after `SESSION_LIFETIME_SECONDS` (8 hours by default). Logging out increments
  the user's session version, invalidating that user's existing sessions.
- Mutating requests require a session CSRF token. Browser JavaScript reads the
  token from the page metadata and sends `X-CSRF-Token`; HTML forms include a
  hidden token. Login and registration are rate-limited using SQLite-backed
  counters.
- Startup performs additive SQLite migrations. It creates `users`, adds a
  nullable `owner_id` to analyses, cameras, and live events, and creates
  indexes. Existing records remain unchanged and unowned; they are not shown to
  any new account. No database recreation or history reassignment is done.
- All analysis, video, evidence, report, clip, camera, event, and live-preview
  routes require an active session and enforce owner filters in SQL. Requests
  for another user's job/camera/event return 404. The only public application
  endpoints are the login/registration pages, landing/about pages, static
  assets, and `/api/health`.
- APIs are same-origin only; the app does not enable cross-origin resource
  sharing. Unsafe methods require CSRF validation. Do not add a wildcard CORS
  policy in a reverse proxy.
- For production, set `APP_ENV=production` and provide a long, random
  `FLASK_SECRET_KEY` through a secret manager or protected environment. For
  example, generate one in PowerShell with
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Production
  startup fails if the key is missing, forces secure cookies, and `run.py`
  disables debug mode. Terminate TLS at a trusted reverse proxy and deploy
  with a production WSGI server; do not expose Flask's development server.
- SQLite and the in-process one-worker inference executor are single-host
  components. Multiple users can use the same process, but this is not a
  multi-host job queue or shared-storage deployment. Protect and back up the
  database, user storage, Flask secret, and `CAMERA_CREDENTIALS_KEY`.
- When deployed behind a proxy, configure trusted client-address forwarding
  only at the proxy boundary. The built-in rate limiter uses the socket peer
  address and does not trust arbitrary `X-Forwarded-For` headers.

To analyze a video:

1. Open **Analyze video**.
2. Browse for or drop a supported video (MP4, AVI, MOV, MKV, MPEG, MPEG4, or
   MPG, subject to installed codecs; maximum 200 MiB).
3. Choose **Upload & analyze**. The server validates the video metadata and
   queues real model inference.
4. Wait for the actual job status to complete, then review the classification,
   score chart, threshold, suspicious intervals, and original/processed video.
5. Use the result page's download link for the processed MP4. History records
   can be viewed or deleted when not running.

Dashboard counters and recent incident reports are computed only from the
authenticated user's analysis records. The system status displays checkpoint
presence and the available compute device.

### Command-line inference

```powershell
python AD_live_perdiction.py input_video.mp4 --output result.mp4
```

Omit `--output` to write the result to a unique file in the system temporary
directory. The CLI prints the classification, threshold, segment count, and
output path.

### Optional explainable analysis

The Flask upload page offers an opt-in explainability checkbox. When enabled:

- The existing 32 smoothed model segment scores are mapped to decoded frames
  using the same frame-to-segment rule as the annotated-video pipeline. The
  timeline is a segment-score projection, not a separately trained
  frame-level detector.
- For the highest-scoring segments that meet the threshold in an abnormal
  video, Grad-CAM is calculated from C3D's final `conv5b` activations. The
  derivative targets that segment's raw sigmoid output; the displayed decision
  score is smoothed. Overlays are upsampled to source frame dimensions and
  correspond to representative frames from 16-frame clips.
- Explanations report the measured score and threshold margin and describe
  Grad-CAM as relative feature attribution. They do not identify people,
  objects, or actions.
- The sigmoid output is **not calibrated confidence or probability**. No
  numeric confidence is reported. The video label still uses the existing
  smoothing, persistence, and anomalous-area rules.
- Grad-CAM is opt-in because it requires a feature replay and additional
  backward passes. It uses the completed inference scores and does not repeat
  the detector's no-gradient scoring pass. At most eight overlays are generated
  per video. If XAI generation fails, the normal inference result and processed
  video remain available and the UI reports that the explanation is unavailable.

The timeline is stored as a memory-mapped NumPy file outside SQLite and can be
read in bounded frame ranges. Flask serves only job-scoped timeline data and
whitelisted heatmap image names. Deleting a history item also removes its
explainability artifacts.

### Automatic anomaly clip generation

After the existing inference has classified the complete video, the background
job takes the same smoothed 32 segment scores and threshold used by the normal
result. It creates events only when the existing video-level classification is
abnormal and one or more temporal segments meet the returned threshold. A
normal classification never produces anomaly clips.

Consecutive above-threshold segments form one event. The configured merge
tolerance can join nearby threshold runs; events whose padded clip windows
overlap are combined so the same footage is not exported twice. Minimum event
duration is applied before extraction. Event start/end times describe the
un-padded model segment boundaries; clip start/end times include the configured
padding and are clamped to the source duration. The event metadata includes
contributing segment indexes, maximum/average score, threshold, and the
segment-resolution estimate.

The detector still has only 32 temporal scores. For example, a 12-minute video
has roughly 22.5 seconds per model segment; the reported boundaries are not
frame-accurate action boundaries. The number of frames represented by each
segment may vary slightly with frame rate and duration. Scores are evidence
from this model, not proof that the footage contains a real-world anomaly.

Clips are written under `storage/clips/<job_id>/` as `anomaly_001.mp4`,
`anomaly_002.mp4`, and so on. FFmpeg performs accurate seeking and H.264
re-encoding with the configured CRF; audio is preserved and re-encoded as AAC
when present, and omitted when absent. A thumbnail and disk-backed
`anomaly_clips.zip` are generated for each job. Clip metadata remains in the
analysis result; no video binary is stored in SQLite. Deleting a job removes
its clip, thumbnail, and ZIP files.

The results page also presents temporal-localization intervals and a bounded
gallery of representative source frames. Frames are sampled at the center of
high-scoring model segments using one additional OpenCV capture and saved under
`storage/evidence/<job_id>/`; the uploaded source is never changed. The default
limit is 12 JPEGs per video. The downloadable JSON incident report is available
from the result page or `GET /api/videos/report/<job_id>`, and sampled images
are served through job-scoped `GET /api/videos/evidence/<job_id>/<filename>`.
Deleting a job removes its report and evidence frames.

Incident reports contain the source video metadata, original smoothed segment
scores and threshold, approximate intervals, optional event classification and
confidence, evidence references, checkpoint identifiers, UTC processing
timestamps, and explicit uncertainty notes. They do not contain uploaded video
bytes or claim that a person, object, or action caused an anomaly.

Localization reuses the inference runner's existing scores and dynamic
threshold. The detector contract remains 32 temporal scores; changing the
segment count would change the trained model interface and is not supported.
Intervals and evidence timestamps are estimates at that segment resolution,
not independent frame-level predictions. Reports identify checkpoint files
without inventing a model version, mark classifier scores uncalibrated, and
state that neither intervals nor sampled frames prove an event's cause or
responsibility.

Flask analysis remains asynchronous. Its status endpoint reports factual
processing stages (model loading, segment scoring, interval grouping, evidence
sampling, clip extraction, and optional Grad-CAM), not synthetic percentage progress. Frame decoding is
streamed in bounded C3D clips; the existing pipeline retains compact C3D
feature vectors for temporal aggregation rather than buffering the entire
decoded video. The web interface offers event metadata, playback, downloads,
and ZIP review.

When XAI was requested, an event includes available Grad-CAM maps for its
contributing model segments. These are C3D feature attributions and do not
identify objects or actions. Event explanations report only measured scores
and threshold comparisons.

Example workflow:

1. Upload and analyze a supported video using the Flask interface.
2. Review **Detected Anomalies**; each card shows the original segment-boundary
   interval, padded clip duration, score evidence, and optional Grad-CAM images.
3. Play or download an individual clip, seek to the event's start in the
   original video, or download the job's ZIP archive.
4. Expand the incident entries to review their classification and timestamped
   evidence frames, or download the JSON incident report.
5. For a normal result, review the full video and score timeline; the clip list
   reports that no anomaly clips were generated.

Run the Flask application from the repository root with:

```powershell
python run.py
```

By default, analysis artifacts are stored below `storage/`. Set
`VIDEO_STORAGE_DIR` before starting Flask to place uploads, processed videos,
clips, and evidence on another local volume. The original C3D detector
continues to use its existing device selection; evidence sampling is bounded
CPU/OpenCV work and does not invoke additional model inference.

### Live and multi-camera monitoring

The Live Monitoring, Camera Management, and Anomaly Events Flask pages reuse
the existing C3D feature extractor and anomaly detector. No live model or
checkpoint is trained or substituted. Each enabled camera has one capture
worker, a rolling 16-frame RGB buffer, and a one-sample bounded queue. A shared
round-robin scheduler serializes inference across cameras so the process uses
one model pair rather than loading weights per camera. When the scheduler falls
behind, stale queued samples are dropped and reported instead of accumulating
latency.

Each scoring sample is prepared with the offline C3D preprocessing and produces
one 4,096-dimensional feature. The default live path averages the most recent
eight descriptors and applies the existing detector to a single temporal
position. It does **not** claim to reproduce the offline 32-segment
video-level classification. The UI displays raw, uncalibrated model scores,
not probabilities. Configured per-camera thresholds, score smoothing,
persistence, hysteresis, and cooldown govern status and event transitions.
The first feature-window samples are warm-up; displayed FPS is actual scoring
throughput, not camera capture FPS or guaranteed real-time performance.

Camera lifecycle states include starting, running, reconnecting, stopping,
stopped, and failed. Capture errors are isolated per camera and retried with
backoff. Maximum active cameras is bounded by `MAX_CONCURRENT_CAMERAS` (default
2). The MJPEG endpoint serves cached frames from the capture worker; it does not
reopen or poll the source for every browser request.

When event recording is enabled, pre-event frames are held in a bounded
buffer and the recorder continues for the configured post-event interval.
Continuous recording uses bounded-duration MP4 segments and prunes old
segments to the configured per-camera retention count. These live recordings
are separate from offline-upload clips. OpenCV capture currently records video
only; live event MP4s do not preserve source audio. Evidence JPEGs are captured
with events. Optional live Grad-CAM is best-effort, disabled by default, and
does not identify objects or actions. Camera deletion stops the worker and
removes that camera's live event/recording artifacts.

#### Camera setup and security

Local webcams use a device index such as `0`; USB cameras can use another
available index. IP cameras use a stream URL supported by the installed
OpenCV/FFmpeg build, for example:

```text
rtsp://<username>:<password>@<camera-ip>:<port>/<stream-path>
```

For safer configuration, the UI also accepts credentials in separate fields.
Credential-bearing URLs, usernames, passwords, and query-token URLs are
Fernet-encrypted in SQLite and are never included in camera API responses.
Set a stable key before saving these sources; losing or changing the key makes
saved credentials unreadable:

```powershell
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
$env:CAMERA_CREDENTIALS_KEY = "<generated-fernet-key>"
```

Network camera URLs must use an exact IP address listed in
`CAMERA_ALLOWED_IPS`; hostname URLs are rejected so a DNS change cannot bypass
the allowlist. Loopback, link-local, multicast, and unspecified addresses are
always rejected. `CAMERA_ALLOWED_PORTS` defaults to `80,443,322,554,8554`.
Configure only trusted camera IPs and the ports they need before starting the
app. Device-index cameras do not need either allowlist. Existing saved
hostname-based camera records remain in SQLite but must be updated to an
approved IP before testing or starting them.

Keep the key in a secret manager or protected environment configuration, not
source control. Camera APIs use the same authenticated user session and
owner-scoped authorization as offline video analyses. The former
`CAMERA_API_KEY` loopback/API-key bypass is no longer an authorization path;
supplying that header without signing in receives `401`.

Use the camera management page to add, test, enable/disable, start/stop, and
remove cameras. `MAX_CONCURRENT_CAMERAS` bounds concurrent work; if hardware
cannot keep up, monitor each camera's processing FPS, inference latency, queue
size, and dropped-frame counters and reduce sampling rate or camera count.
Supported RTSP protocols/codecs depend on OpenCV's installed FFmpeg backend.
No webcam, CCTV, or RTSP device compatibility is claimed until tested on the
target machine. No hardware throughput or CPU/RAM benchmark is claimed here.

The Flask dashboard exposes a continuous MJPEG live view, camera status grid,
filters, alert tone/mute control, event list, evidence, optional Grad-CAM, and
event clip playback/download.

Troubleshooting:

- If credentials cannot be saved, set a valid `CAMERA_CREDENTIALS_KEY` and
  restart Flask.
- If saved credentials cannot be decrypted, restore the original key; do not
  overwrite the camera records.
- If a stream cannot open, confirm the URL, network reachability, codec support,
  and that the OpenCV build includes FFmpeg. Use **Test connection** before
  starting monitoring.
- If camera APIs return `401`, sign in to the same-origin workspace and retry.
- If dropped frames or inference latency rise, lower each camera's scoring
  cadence or reduce simultaneous cameras; capture and inference rates can differ.
### Optional PyQt desktop interface

```powershell
python -m pip install -r requirements-gui.txt
python video_demo.py --ad_model exps/models/epoch_80000.pt
```

Interactive playback and controls are not as thoroughly verified as the
inference pipeline and Flask path.

## Interpreting scores and results

- The detector emits a score for each of the 32 temporal segments. Scores come
  from the model; they are not fabricated chart values.
- The result page's **Maximum anomaly score** is the maximum smoothed segment
  score returned by the production pipeline. The displayed threshold is
  computed by that same pipeline.
- The `normal`/`abnormal` label is the pipeline's video-level classification,
  which also considers smoothing, score runs, and anomalous-area requirements.
  It is not simply a claim that any single score is a calibrated probability.
- Suspicious intervals and extracted event boundaries are based on above-
  threshold model segments in an evenly mapped video timeline. Extracted event
  boundaries are approximate at the 32-segment temporal resolution; padding is
  included only in the clip, not in the reported anomaly interval.
- A highlighted MP4 is generated from the source frames. The original file is
  preserved separately. Alarm audio is associated with an abnormal result when
  the existing output pipeline can mix it.

The sample video's output is useful for checking the pipeline, not for judging
accuracy: no ground-truth label is supplied.

## Flask API

All JSON responses use `{"success": true, "data": ...}` on success and a
`success: false` error object on API failures. Media routes return video bytes.
No arbitrary server path is returned. Except for `/api/health`, API routes
require an active user session. All unsafe requests also require a CSRF token.
The browser sends the token automatically; command-line clients must preserve
the session cookie and send the `csrf_token` obtained from the login/dashboard
page as `X-CSRF-Token`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` / `POST` | `/register` | Create an account with validated username, email, and password |
| `GET` / `POST` | `/login` | Start a signed-cookie session |
| `POST` | `/logout` | Invalidate the current user's sessions and sign out |
| `GET` | `/api/auth/me` | Return the active account's public fields |
| `POST` | `/api/auth/logout` | JSON logout endpoint |
| `GET` | `/api/health` | App health and timestamp |
| `GET` | `/api/system/status` | Model-file presence, cached status, compute device, FFmpeg availability |
| `POST` | `/api/videos/upload` | Validate and store multipart field `file` |
| `POST` | `/api/videos/analyze` | Queue an uploaded `job_id` |
| `GET` | `/api/videos/status/<job_id>` | Read job lifecycle state |
| `GET` | `/api/videos/result/<job_id>` | Read completed scores, threshold, intervals, and media URLs |
| `GET` | `/api/videos/report/<job_id>` | Download the authenticated user's incident JSON report |
| `GET` | `/api/videos/evidence/<job_id>/<filename>` | Read a whitelisted evidence JPEG belonging to the job |
| `GET` | `/api/videos/clips/<job_id>` | List detected anomaly events and clip metadata |
| `GET` | `/api/videos/clips/<job_id>/<event_id>` | Stream an extracted anomaly MP4 |
| `GET` | `/api/videos/clips/<job_id>/<event_id>?download=1` | Download one anomaly clip |
| `GET` | `/api/videos/clips/<job_id>/<event_id>/thumbnail` | Read a generated clip thumbnail |
| `GET` | `/api/videos/clips/<job_id>/archive.zip` | Download all anomaly clips for the job |
| `GET` | `/api/videos/history` | List only the signed-in user's recent analyses (up to 50) |
| `GET` | `/api/videos/original/<job_id>` | Stream the source video |
| `GET` | `/api/videos/processed/<job_id>` | Stream the processed MP4 |
| `GET` | `/api/videos/processed/<job_id>?download=1` | Download the processed MP4 |
| `GET` | `/api/videos/timeline/<job_id>?max_points=1200` | Return sampled per-frame projected scores; use `start_frame` and `limit` for an exact range |
| `GET` | `/api/videos/explanations/<job_id>/<filename>` | Serve a generated job-scoped Grad-CAM JPEG |
| `DELETE` | `/api/videos/<job_id>` | Delete a non-running job and its associated files |

Unauthorized API requests return `401`; a valid identifier owned by another
user is indistinguishable from a missing resource and returns `404`. Invalid
CSRF tokens return `400`.

Live camera APIs:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` / `POST` | `/api/cameras` | List safe camera settings and status / add camera |
| `GET` / `PUT` / `DELETE` | `/api/cameras/<camera_id>` | Read safe settings / update / stop worker and remove camera |
| `POST` | `/api/cameras/<camera_id>/test` | Test source connection and read one frame |
| `POST` | `/api/cameras/<camera_id>/start` | Start a bounded capture worker |
| `POST` | `/api/cameras/<camera_id>/stop` | Stop monitoring and release capture resources |
| `GET` | `/api/live/status` | Read only the signed-in user's camera statuses and counts |
| `GET` | `/api/live/cameras/<camera_id>/status` | Read one camera's status and performance counters |
| `GET` | `/api/live/cameras/<camera_id>/stream.mjpg` | Stream the cached live preview as MJPEG |
| `GET` | `/api/live/cameras/<camera_id>/events` | List events for one camera |
| `GET` | `/api/live/events` | Filter events using `camera_id`, ISO-8601 `start`/`end`, `status`, `severity`, and `reviewed` |
| `GET` | `/api/live/events/<event_id>` | Read safe event metadata and media URLs |
| `PATCH` | `/api/live/events/<event_id>/review` | Set `{"reviewed": true}` or false |
| `GET` | `/api/live/events/<event_id>/clip` | Stream a finalized live event clip |
| `GET` | `/api/live/events/<event_id>/clip?download=1` | Download a finalized live event clip |
| `GET` | `/api/live/events/<event_id>/thumbnail` | Read the event evidence JPEG |
| `GET` | `/api/live/events/<event_id>/xai` | Read an available live Grad-CAM JPEG |

The browser upload page sends the active session cookie and CSRF header. A
successful upload response (`201`) includes a UUID `job_id`, display filename,
video duration, width, height, FPS, and status `uploaded`. Start inference
using that ID with the authenticated session; the browser sends the CSRF
header automatically.

The `explainability` option is optional and defaults to `false`. The request
also accepts `object_detection` (defaults to `false`) and
`object_detection_all_frames` (defaults to `false`; requires object detection).
The latter can greatly increase processing time. The request
returns `202 Accepted` with status `queued`. Poll
`GET /api/videos/status/<job_id>` until `completed` or `failed`, then request
`GET /api/videos/result/<job_id>`. A completed result contains `is_anomaly`,
`status`, `anomaly_score`, `threshold`, the `scores` array, `duration`,
`processing_seconds`, `alarm_triggered`, `suspicious_intervals`, and media
URLs. It also contains `anomaly_clips` with `available`, `event_count`,
`events`, and an optional archive URL. Each event reports its ID, original
segment-boundary timestamps, padded clip bounds/duration, maximum and average
scores, threshold, contributing segments, safe media URLs, and any associated
Grad-CAM references. New results also include backward-compatible
`activity_classification` and `object_detection` objects. Activity results
report a supported label only when the optional classifier is available and
meets its configured threshold. Object results contain sampled frame indexes,
timestamps, source-resolution bounding boxes, detector scores, and whether
each frame overlaps a suspicious model segment. Older stored results need
neither field and remain viewable. The `annotated` media URL aliases the
processed-video URL. The status response includes the current `progress_stage`.
New results include `base_processing_seconds` and
`optional_enrichment_seconds`; the latter covers all stages after base model
inference (including clips and requested Grad-CAM), not just optional model
runtime. Activity, object-detection, and object-annotation stage durations are
also recorded separately when applicable.
Duplicate analysis requests return `409`; pending results return `202`.

Each analysis and camera artifact is checked against the authenticated user's
owner ID on the server. Legacy rows with no owner remain inaccessible to
registered users. `/api/health` is intentionally public; model status and all
analysis or camera resources require authentication.

## Training, evaluation, and conversion

Extract clip features from a video directory:

```powershell
python feature_extractor.py --dataset_path "path\to\videos" --save_dir features --pretrained_3d c3d.pickle
```

The extractor also accepts `--model_type c3d|i3d|mfnet`. Production anomaly
inference in this repository uses C3D.

Train the anomaly detector after preparing feature files and a training
annotation file containing both normal and anomalous examples:

```powershell
python TrainingAnomalyDetector_public.py --features_path features --annotation_path Train_Annotation.txt
```

Evaluate with features and frame-interval annotations:

```powershell
python generate_ROC.py --features_path features --annotation_path Test_Annotation.txt --model_path exps/models/epoch_80000.pt
```

The evaluation script plots ROC and reports AUC/accuracy only when appropriate
annotated data is supplied. These operations have synthetic smoke-test
coverage, but full dataset extraction, training, and evaluation are unverified
because required features and annotations are absent.

Convert a compatible source C3D state dictionary without overwriting existing
weights:

```powershell
python convert.py --input c3d-pretrained.pth --output c3d-converted.pickle
```

### Kaggle dataset inventory and selective cache

The dataset tools inspect Kaggle metadata and paginated file listings without
downloading dataset contents. Downloads require one explicit file path from
the inspected inventory; whole-dataset downloads are not exposed by the CLI,
and archive files are rejected.
Files are stored outside the repository in `ANOMOLOY_DATA_CACHE` (default:
`%USERPROFILE%\.cache\anomoly\datasets`) and recorded by version, file path,
size, and SHA-256 in the external cache manifest. The Flask application never
downloads datasets. No video or image bytes are stored in SQLite.

Install the optional KaggleHub dependency, set an external cache path, and
point Kaggle at the local credentials directory if it is not the default:

```powershell
python -m pip install -r requirements-datasets.txt
$env:ANOMOLOY_DATA_CACHE = "D:\AnomolyDataCache"
$env:KAGGLE_CONFIG_DIR = Join-Path $env:USERPROFILE ".kaggle"
```

Kaggle authentication was verified using the existing
`%USERPROFILE%\.kaggle\kaggle.json`; credentials are never read into logs or
stored in the repository. The CLI retrieves only individual file paths.
KaggleHub unwrapped the API's per-file ZIP responses; the extracted payloads
matched the requested filenames and metadata sizes. No complete dataset archive
was requested or extracted.

Inspect or refresh metadata and write the full inventory outside the repository:

```powershell
python -m training.dataset_inspector --datasets atm_positions anomalous_action xd_violence --cache-dir $env:ANOMOLOY_DATA_CACHE
```

Retrieve specific files from the inspected inventory. These examples are
individual samples, not bulk-download commands:

```powershell
python -m training.dataset_downloader --dataset atm_positions --file "Dataset_atm/new_coords.csv" --cache-dir $env:ANOMOLOY_DATA_CACHE
python -m training.dataset_downloader --dataset anomalous_action --file "Anomalous Action Detection Dataset( Ano-AAD)/abnormal class/Attack/07.mp4" --cache-dir $env:ANOMOLOY_DATA_CACHE
python -m training.dataset_downloader --dataset xd_violence --file "train/Explosion/Explosion_v=Gm73TwtUyGY___1_label_G-0-0.mp4" --cache-dir $env:ANOMOLOY_DATA_CACHE
```

Cached files are reused on subsequent requests. Remove only manifest-recorded
sample files after training:

```powershell
python -m training.dataset_downloader --clean-cache --cache-dir $env:ANOMOLOY_DATA_CACHE
```

#### Metadata inventory and sample inspection

The inventory came from Kaggle's paginated file-list API. Directory labels are
kept in their source-specific namespaces; similarly named categories are not
merged. Only the files below (plus the small ATM script that describes the CSV
writer) were retrieved. The external cache contains no complete dataset.

| Dataset | Version / total listed size | Actual listed formats and counts | Folder-based label candidates | License/access notes |
|---|---:|---|---|---|
| ATM Positions | v1 / 5,749,938,548 bytes | 17,894 JPG, 11 MP4, 2 PNG, 1 CSV, 1 PY (17,909 files) | Exiting 3,529; Looking_back_left 3,607; Looking_back_right 3,326; Normal 3,548; Suspicious 3,884. | Kaggle metadata says MIT; the dataset description says CC BY 4.0. Review attribution/terms before training or redistribution. |
| Anomalous Action Detection (Ano-AAD) | v1 / 9,244,352,377 bytes | 395 MP4; no annotation sidecars listed | Arrest 49; Attack 38; Burglary 48; Explosion 49; Fighting 50; Ill-treatment 32; Normal Videos 41; Traffic Irregularities 13; fire-raising 49; violence 26. | CC BY-NC-SA 4.0; training/use is gated by an explicit noncommercial confirmation. Labels are video-level directory labels; temporal annotations were not listed. |
| XD-Violence Single-Label Edition | v2 / 81,940,657,959 bytes | 4,464 MP4; no annotation sidecars listed | Abuse 38; CarAccident 468; Explosion 358; Fighting 484; Normal 2,349; Riot 473; Shooting 294. Official folders: train 3,711, test 753. | Kaggle license is `Unknown`; its card says 4,463 videos while the listing has 4,464. Training requires an explicit license-review confirmation. |

The sample inspection confirmed:

* **ATM Positions:** `new_coords.csv` has no header; it contains 17,056 rows of
  133 comma-separated values. The included script documents a class ID followed
  by 33 MediaPipe pose landmarks (`x`, `y`, `z`, visibility). IDs map to
  Normal, Looking_back_left, Looking_back_right, Suspicious, and Exiting. The
  observed row counts are 3,548 / 3,607 / 3,326 / 3,046 / 3,529 respectively;
  the Suspicious pose count differs from the JPG inventory count (3,884).
  There is no video ID or timestamp in the CSV, so pose rows cannot be safely
  split by source video. The current event classifier uses only the original
  video files; with two or three videos per ATM class, the three-way grouped
  split rejects this dataset as too small.
* **Ano-AAD:** the sampled Attack and Normal videos decoded at 320×240, 30 FPS,
  with durations of about 12.0 and 80.3 seconds. Sampled frames visually
  agreed with their folders. The dataset card describes video-level action
  categories, but the file inventory contains no temporal or box annotations.
* **XD-Violence:** the sampled Explosion clip decoded at 640×360, 24 FPS,
  about 1.42 seconds; Normal decoded at 320×240, 24 FPS, about 10.1 seconds.
  Their frames agreed with their folders. The card describes a curated
  single-label edition and says multi-label videos were removed. The classifier
  uses folder labels and the published train/test folders; it does not infer
  label meanings from `label_*` filename tokens or claim temporal boundaries.

The MC3-18 trainer reads only manifest-recorded, selected MP4 files under the
external cache. Labels include the dataset namespace (for example
`xd_violence::Explosion`) so incompatible taxonomies are never silently merged.
XD-Violence's official test partition is preserved and repeated source IDs in
filenames are grouped. AAD/ATM do not provide source-scene IDs; exact duplicate
files are grouped by SHA-256, but near-duplicate scene leakage cannot be ruled
out. The CSV pose rows and ATM extracted JPGs are not mixed into video training.

The event classifier is independent of the existing C3D anomaly detector and
is disabled when its separate checkpoint is absent. It classifies only the
highest-scoring suspicious interval; low-confidence predictions remain
`Unknown / Unclassified`. Training reads local cached files only and never
downloads data. At present, only a few inspection samples are cached, which is
insufficient for a valid split or training run. No trained event checkpoint or
training metrics are claimed.

#### Optional event-classifier preparation, training, and evaluation

The MC3-18 pipeline consumes only individually selected files already present
in the external cache. It never downloads datasets. The preparation step
checks each selected file against its inventory size and manifest SHA-256,
decodes the configured number of evenly sampled frames, rejects missing or
unknown labels and unsupported formats, reports exact duplicates, and records
per-dataset/per-class counts and license provenance. Exact duplicate videos
are kept once; duplicate bytes with conflicting labels invalidate preparation.
Source groups remain together across splits. XD-Violence's official test
partition is retained; ATM/Ano-AAD only permit exact-file grouping because
source-scene IDs are not supplied.

Set PowerShell variables (or use the safe defaults in
[`.env.example`](.env.example)). The defaults target a small GPU: batch size 1,
16 frames, 112-pixel crop, and automatic mixed precision only when CUDA is
available. Transfer learning uses the existing local Kinetics-400 MC3-18
checkpoint at `models\activity\mc3_18_kinetics400.pth`; the C3D, anomaly
detector, and activity checkpoint are not modified.

```powershell
$env:ANOMOLOY_DATA_CACHE = "D:\AnomolyDataCache"
$env:EVENT_CLASSIFIER_EXPERIMENTS_DIR = "models\event_classifier\experiments"
$env:EVENT_CLASSIFIER_INIT_WEIGHTS_PATH = "models\activity\mc3_18_kinetics400.pth"
$env:EVENT_CLASSIFIER_BATCH_SIZE = "1"
$env:EVENT_CLASSIFIER_EPOCHS = "20"
$env:EVENT_CLASSIFIER_LEARNING_RATE = "0.0001"
$env:EVENT_CLASSIFIER_CLIP_FRAMES = "16"
$env:EVENT_CLASSIFIER_RESOLUTION = "112"
$env:EVENT_CLASSIFIER_UNFREEZE_LAYERS = "layer4"
$env:EVENT_CLASSIFIER_DEVICE = "auto"
$env:EVENT_CLASSIFIER_MIXED_PRECISION = "auto"
```

First prepare and inspect a report without starting training:

```powershell
python -m training.train_event_classifier `
  --datasets atm_positions anomalous_action xd_violence `
  --cache-dir $env:ANOMOLOY_DATA_CACHE `
  --prepare-only `
  --experiment-name selected-sample-preflight
```

This writes `dataset_report.json` and `experiment_config.json` to a new,
ignored experiment directory under `models\event_classifier\experiments\`.
Reports include selected video counts, labels, sizes, hashes, source-group
strategy, decode status, duplicate files, and license notes. A report-only run
may also record why the current selection cannot be split; it does not create a
checkpoint.

After you have enough distinct source groups in every class and have reviewed
the applicable terms, train a new experiment. The example below is
**intentionally not runnable until the XD-Violence license review confirms
permission**:

```powershell
python -m training.train_event_classifier `
  --datasets anomalous_action xd_violence `
  --cache-dir $env:ANOMOLOY_DATA_CACHE `
  --experiment-name aad-xd-mc3-finetune-01 `
  --init-weights $env:EVENT_CLASSIFIER_INIT_WEIGHTS_PATH `
  --batch-size 1 --epochs 20 --learning-rate 0.0001 `
  --clip-frames 16 --resolution 112 --unfreeze-layers layer4 `
  --device auto --mixed-precision auto `
  --confirm-noncommercial-use --confirm-xd-license-review
```

Ano-AAD requires explicit noncommercial-use acknowledgment. ATM requires
`--confirm-atm-license-review` because its Kaggle metadata says MIT while its
description says CC BY 4.0. XD-Violence is listed as `Unknown`; its confirmation
flag is not a license grant, and training must wait until you have independently
verified permission. Do not select or acknowledge a dataset whose terms you
cannot comply with. No video or annotation is redistributed by this pipeline.

Each successful run uses a unique experiment directory and refuses to reuse an
existing one. It contains:

```text
models/event_classifier/experiments/<experiment-name>/
  best_checkpoint.pt
  dataset_report.json
  experiment_config.json
  split_manifest.json
  training_history.json
  classification_report.json
  confusion_matrix.png
  training_curves.png
  metrics.json
  evaluations/<unique-run>/
```

The trainer uses class-weighted loss, seeded splits and loaders, mild clip-wide
brightness/contrast augmentation (no flips that could reverse directional
labels), a ReduceLROnPlateau scheduler, early stopping on validation macro F1,
and a validation-selected best checkpoint. Only that checkpoint is evaluated
on the held-out test split. Test metrics include per-class precision/recall/F1,
macro and weighted F1, a confusion matrix, and a majority-class baseline. Small
test sets receive an explicit warning. No training accuracy is presented as
test accuracy.

Evaluate a completed run later. Evaluation revalidates the cached hashes and
saved split manifest, reads only the held-out test split, and writes to a new
non-overwriting evaluation subdirectory. It filters the current cache to the
paths and exact dataset versions recorded in that experiment, so later cache
additions cannot change its selection; missing or changed saved inputs are
rejected:

```powershell
$experiment = "models\event_classifier\experiments\aad-xd-mc3-finetune-01"
python -m training.evaluate_event_classifier `
  --experiment-dir $experiment `
  --cache-dir $env:ANOMOLOY_DATA_CACHE `
  --device auto
```

For CPU-only operation or limited memory, use `--device cpu --mixed-precision off`.
If CUDA reports out-of-memory, keep batch size at 1 and lower `--resolution`
and/or `--clip-frames`; the trainer reports this recovery guidance without
silently switching devices. `--unfreeze-layers` accepts `fc` plus any
comma-separated combination of `layer1` through `layer4`, `conv1`, `bn1`, or
`all`.

To enable a trained experiment in Flask, point
`EVENT_CLASSIFIER_CHECKPOINT_PATH` at that experiment's `best_checkpoint.pt`
and restart the app. A missing or invalid optional checkpoint leaves the
original C3D anomaly workflow available.

The current external cache was report-preflighted: six selected videos (two
per dataset) decoded successfully and had matching inventory sizes and hashes.
There is only one independent source group in each sampled class, so grouped
train/validation/test splitting correctly rejects this selection. No real-data
training or accuracy result is claimed. On this host, PyTorch reports
`2.10.0+cpu`, `torch.cuda.is_available() == False`, and no CUDA runtime; use
`--device auto` for CPU fallback here. The local Kinetics checkpoint was
successfully loaded for a transfer-learning smoke check, but no optimizer step
was run on it.

## Tests and verification

Install test dependencies and run the complete suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The test suite covers Flask pages and API responses, upload validation, SQLite
job/history operations, synthetic video processing, model/checkpoint loading,
threshold behavior, output generation, FFmpeg/audio handling, training and
evaluation smoke tests, explainability and failure handling, anomaly clip
generation, camera credential handling, live event workflows, optional-model
unavailable/success/threshold handling, batched detections, annotation, and
worker shutdown. Optional-model tests use mocked model outputs and do not
download weights.

On the current Python 3.10.9 environment, `python -m pytest -q` passed **99
tests** with 14 upstream Matplotlib/PyParsing deprecation warnings.

An additional real-model Flask background-job run processed the local
`input_video.mp4` with `c3d.pickle` and `exps/models/epoch_80000.pt`. The job
completed as abnormal with 32 scores at a `0.05` threshold, generated a
processed MP4, returned explainability artifacts with eight Grad-CAM heatmaps,
and left the source video unchanged. This sample has no verified label, so it
validates pipeline execution and media delivery—not detection accuracy.
Physical-camera testing, GPU testing, and labeled accuracy evaluation were
not performed.

A separate `python run.py` smoke test used the real HTTP upload and background
inference workflow on `input_video.mp4`. The job completed with the existing
binary result and 32 anomaly scores while optional weights were absent:
activity classification was `unclassified` and requested object detection was
`unavailable`; neither prevented the primary analysis. This verifies optional
failure isolation. At the time of this earlier run, optional weights were
absent. Object coordinates, activity-label presentation, and annotation are
also tested with mocked model outputs. On that run, base C3D/detector inference
took 8.734 seconds and all post-inference
enrichment took 0.344 seconds; the unavailable object detector check itself
took 0.015 seconds. These are one-run measurements on this machine, not a
hardware benchmark, and do not estimate the cost of loaded optional models.

### Real optional-weight verification

The local optional checkpoints were subsequently loaded and exercised on
`input_video.mp4` with Python 3.10.9, CPU-only PyTorch 2.10.0, Torchvision
0.25.0, and OpenCV 4.11.0. The object checkpoint loaded as SSDLite320
MobileNetV3-Large (3,440,060 parameters; 91 COCO categories) in 0.405 seconds.
It processed all 195 frames in 13.733 seconds and returned 876 detections:
440 cars, 328 trucks, 106 buses, and 2 keyboards. MC3-18 loaded its 11,695,440
parameters and 400 Kinetics labels in 0.217 seconds.

An actual Flask upload requested all-frame detection. The API returned 32
anomaly scores, the abnormal result, 195 sampled-frame records, the activity
label `garbage collecting` with uncalibrated score `0.419634`, and completed
object annotation. The activity stage took 0.813 seconds, object inference
13.156 seconds, annotation 0.641 seconds, and the complete job 23.609 seconds.
The verification server temporarily used
`ACTIVITY_CLASSIFIER_MIN_CONFIDENCE=0.0` to exercise the classified API/UI
path. With the configured default threshold of 0.5, the same actual MC3 output
is correctly returned as unclassified. The sample has no ground truth; the
generic label is not evidence that the depicted activity occurred.

All 876 boxes were within the original 320×240 frame bounds and their
timestamps matched `frame_index / FPS`. A decoded anomaly-associated output
frame retained 320×240 resolution and showed the expected colored box border
(908 measured border pixels). The processed-video API returned `206
video/mp4`. Browser inspection confirmed the result page displayed the actual
activity label/score, detected-object rows/coordinates, and processed video.

To confirm the optional stages did not alter the primary model, a standalone
real `full_video_pipeline` run was compared with the Flask result: all 32
scores matched exactly (maximum difference 0), the threshold was `0.05` in
both, and both classified the video as abnormal. An API run with corrupt
optional checkpoint files also completed with the same exact scores; activity
was unclassified and object detection unavailable. The invalid files produced
logged `UnpicklingError` causes, handled as optional-stage failures. A prior
real run with missing optional weights likewise completed the primary
inference.

SHA-256 checks before and after these runs were unchanged for `c3d.pickle`
(`C90B00254CBAA226D452E1C8BCC08F771CDC7A84E03991A96A58790CC308962B`) and
`exps/models/epoch_80000.pt`
(`9CBFFE0B8831ED2C5AC82BE4B40F10699B1A27FBA84226A40161C6A381832510`).
`backend/inference.py` and `feature_extractor.py` hashes also matched across
the API run. No anomaly preprocessing, smoothing, threshold, checkpoint, or
feature-extraction code was changed for this verification. Measurements are
from one CPU machine and are not an accuracy or throughput benchmark.

## Known limitations and future improvements

Known limitations:

- Flask uses a single in-process worker. Jobs are not resumed after a server
  restart, and scaling across multiple server processes is not implemented.
- Uploaded-video APIs still lack authentication, authorization, rate limiting,
  and multi-user isolation. Camera APIs use loopback/API-key access only; these
  protections are not a substitute for production authentication. The default
  bind address is loopback.
- Live raw-score thresholds are configurable heuristics, not calibrated
  probabilities or validated operating points. Live scoring uses a rolling
  single-descriptor input and is not equivalent to offline 32-segment
  classification. Thresholds require labeled validation data.
- One local webcam was smoke-tested; CCTV and RTSP operation have not been
  verified. Supported codecs depend on the target OpenCV/FFmpeg build. The
  measured webcam run above is not a representative benchmark.
- Live OpenCV event recordings contain video only; they do not capture source
  audio.
- Model thresholds are heuristic; labeled validation data is needed to assess
  false-positive and false-negative behavior.
- XAI scores are projected from 32 segments to frames; temporal precision is
  limited by the original detector. Grad-CAM maps are low-resolution feature
  attributions, not object/action explanations or causal proof.
- XAI behavior is covered with synthetic models and data, and real-model
  artifact generation and UI rendering were smoke-tested. Grad-CAM localization
  quality has not been independently evaluated or reviewed by a human.
- CUDA, full dataset training, ROC evaluation on real annotations, and
  interactive PyQt behavior were not verified.
- The Chart.js library is loaded from a CDN; without network access, the
  numerical result and interval list remain available but the chart may not.
- Browser video preview depends on installed browser codecs.

Potential future work (not currently implemented):

- Add authentication, user isolation, upload quotas, and production WSGI
  deployment configuration.
- Move background jobs to a durable task queue with restart recovery.
- Package Chart.js locally and add browser automation to continuous
  integration.
- Evaluate thresholds and model quality on a labeled dataset, including
  calibration and false-positive/negative analysis.
- Add job cancellation, retention policies, and paginated history.

## License and acknowledgements

No `LICENSE` file or explicit license terms were found in the repository.
Check with the project owner before redistribution or reuse. No supported
third-party acknowledgement or citation statement was found, so none is
asserted here.
