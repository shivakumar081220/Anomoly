# Video Anomaly Detection by Amplifying Abnormal Events

This repository implements video anomaly detection using a pretrained C3D
feature extractor and a trained segment-level anomaly detector. It includes a
Flask web application, the original Streamlit interface, a command-line
inference entry point, an optional PyQt video demo, and scripts for feature
extraction, training, and ROC evaluation.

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
- Provide both local application interfaces and reusable training/evaluation
  scripts.

This is a research/demo application, not a certified security product. Model
predictions must be reviewed in context.

## Features and implementation status

| Area | Status |
|---|---|
| Flask upload, validation, background analysis, result/history pages, and media APIs | Implemented; upload and real-model workflow tested locally |
| Optional explainability timeline and C3D Grad-CAM evidence | Implemented; synthetic attribution and API tests pass; real-model visual quality has not been evaluated |
| Streamlit video inference and result display | Implemented; optional explainability view added |
| Live and multi-camera monitoring | Flask camera APIs/dashboard use the shared C3D/detector pair; a local webcam smoke test and mocked multi-camera tests passed; CCTV/RTSP hardware is unverified |
| Streamlit live camera controls and event review | Implemented as a client of the Flask camera API; continuous MJPEG viewing is provided by the Flask page |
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

### Flask request flow

```text
Browser
  -> Flask pages and JSON routes (backend/routes/)
  -> secure upload + OpenCV validation
  -> SQLite job metadata and UUID-scoped file references
  -> single in-process background worker
  -> backend.inference.full_video_pipeline
  -> existing C3D + anomaly detector
  -> processed MP4 + scores/threshold/intervals
  -> results page, chart, original/output video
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
│   ├── routes/                # HTML, video, prediction, and system routes
│   ├── services/              # Inference, XAI, clips, camera/event storage, live workers
│   ├── static/                # CSS and JavaScript frontend
│   ├── templates/             # Flask pages
│   └── utils/                 # Validation, storage paths, logging, video metadata
├── network/                   # C3D, anomaly detector, and alternate architectures
├── utils/                     # Shared transforms/device/model utilities
├── exps/models/               # Trained anomaly-detector checkpoints
├── dataset/                   # Present video assets; not a complete train/eval set
├── storage/                   # Uploads, processed videos, anomaly clips, temp files, SQLite
├── tests/                     # Inference, Flask, XAI, and clip extraction tests
├── app.py                     # Original Streamlit application
├── AD_live_perdiction.py      # CLI inference entry point
├── feature_extractor.py       # Video feature extraction
├── TrainingAnomalyDetector_public.py
├── generate_ROC.py            # ROC/AUC evaluation
├── convert.py                  # C3D checkpoint conversion utility
├── c3d.pickle                  # Pretrained C3D weights
├── requirements.txt
├── requirements-dev.txt
├── requirements-gui.txt
├── environment.yml
├── run.py                      # Flask entry point
└── start.py                    # Supervised Flask + Streamlit startup
```

Existing model and training files remain in their original locations to
preserve their imports and checkpoint compatibility.

## Technologies

- Python 3.10
- PyTorch and torchvision
- OpenCV, NumPy, SciPy, Pillow, and imageio
- FFmpeg (system executable or the `imageio-ffmpeg` fallback)
- Flask and SQLite
- Streamlit and Matplotlib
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

### Get the large files first (Git LFS)

`c3d.pickle` (about 245 MB) and everything under `dataset/` are stored with
Git LFS. A plain `git clone` without LFS leaves tiny text pointer files in
their place, and the app then fails when it loads the model. After cloning:

```bash
git lfs install
git lfs pull
```

Check that `c3d.pickle` is a few hundred MB, not a few hundred bytes.

### Windows (PowerShell)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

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

## Calibrating the anomaly threshold

The built-in threshold (clipped to 0.030-0.050) is a heuristic and can flag
videos whose scores are uniformly low. To choose a threshold from your own
labeled videos, put them in two folders and run:

```bash
python calibrate_threshold.py --normal path/to/normal --anomaly path/to/anomaly
```

It scores every video with the production pipeline, reports AUC, and prints the
threshold that best separates the two groups (Youden's J) with its true/false
positive rates. Use at least a few dozen videos per class; results from very
small sets are not reliable.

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
| `VIDEO_STORAGE_DIR` | `<repo>/storage` | Root for uploads, processed output, temp files, and default DB |
| `VIDEO_DATABASE_PATH` | `<storage>/history.sqlite3` | SQLite database path |
| `ANOMALY_CLIP_MERGE_TOLERANCE_SECONDS` | `0.5` | Maximum gap between above-threshold model segments to merge |
| `ANOMALY_CLIP_MINIMUM_DURATION_SECONDS` | `1.0` | Drop shorter segment-level events |
| `ANOMALY_CLIP_PADDING_SECONDS` | `3.0` | Seconds added before and after each event, clamped to video bounds |
| `ANOMALY_CLIP_VIDEO_CRF` | `18` | H.264 quality setting for extracted clips (0–51) |
| `CAMERA_CREDENTIALS_KEY` | unset | Required Fernet key before saving camera credentials or stream URLs with query tokens |
| `CAMERA_API_KEY` | unset | Optional API key required for camera APIs accessed from non-loopback clients |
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
| `ANOMOLOY_BACKEND_URL` | `http://127.0.0.1:5000` | Flask base URL used by the Streamlit camera/event pages |
| `FLASK_HOST` | `127.0.0.1` | Flask bind address |
| `FLASK_PORT` | `5000` | Flask port |
| `FLASK_DEBUG` | unset/false | Set to `true` only for local development |

The upload limit is 200 MiB. Runtime files are stored outside SQLite; history
stores metadata and relative file references.

## Run the applications

### Unified startup (recommended)

From the repository root, start both services with:

```powershell
python start.py
```

The supervisor runs Flask (`run.py`) as a managed background child and runs
Streamlit (`app.py`) as the foreground service, forwarding both services'
console output. Flask is available at `http://127.0.0.1:5000` and Streamlit at
`http://localhost:8501` by default. Existing `FLASK_HOST`, `FLASK_PORT`,
`STREAMLIT_SERVER_ADDRESS`, and `STREAMLIT_SERVER_PORT` settings continue to
apply. If either child exits, the supervisor stops the other and returns a
non-zero status for an unexpected service exit. Press **Ctrl+C** in the
supervisor terminal to stop both; it sends a graceful shutdown first and
forcibly terminates any child that does not exit within ten seconds.

The supervisor launches the existing entry points in separate processes; it
does not import a second Flask app, load models, or start camera workers itself.
Live camera APIs and their single shared inference scheduler remain owned by
the Flask backend. Keep the existing credential environment variables set in
the terminal before running `python start.py` when needed.

### Flask web application

From the repository root:

```powershell
python run.py
```

Open `http://127.0.0.1:5000`. The app binds to loopback by default and is a
development server, not a production WSGI deployment.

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

Dashboard counters are computed from completed local analysis records. The
system status displays checkpoint presence and the available compute device.

### Original Streamlit application

The original interface remains available:

```powershell
streamlit run app.py
```

Streamlit opens its local browser page. Upload a supported file and review the
processed video, anomaly classification, score plot, alarm audio when
applicable, and download button.

The Streamlit sidebar also provides **Live Monitoring**, **Camera Management**,
and **Anomaly Events**. These pages call the Flask camera APIs; run Flask
alongside Streamlit. The Streamlit live page can request a one-time preview
frame, while the Flask Live Monitoring page provides the continuous MJPEG
feed. Set `ANOMOLOY_BACKEND_URL` if Flask is not at its default local address.
If the backend is remote and uses `CAMERA_API_KEY`, configure the same key in
the Streamlit process environment.

### Command-line inference

```powershell
python AD_live_perdiction.py input_video.mp4 --output result.mp4
```

Omit `--output` to write the result to a unique file in the system temporary
directory. The CLI prints the classification, threshold, segment count, and
output path.

### Optional explainable analysis

The Flask upload page and Streamlit interface offer an opt-in explainability
checkbox. When enabled:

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

Flask analysis remains asynchronous. Its status endpoint reports factual
processing stages (model loading, segment scoring, grouping, clip extraction,
and optional Grad-CAM), not synthetic percentage progress. Frame decoding is
streamed in bounded C3D clips; the existing pipeline retains compact C3D
feature vectors for temporal aggregation rather than buffering decoded video
frames. Streamlit writes uploaded content to a temporary file in chunks and
offers the same event metadata, playback, download, and ZIP review.

When XAI was requested, an event includes available Grad-CAM maps for its
contributing model segments. These are C3D feature attributions and do not
identify objects or actions. Event explanations report only measured scores
and threshold comparisons.

Example workflow:

1. Upload and analyze a supported video using the Flask or Streamlit interface.
2. Review **Detected Anomalies**; each card shows the original segment-boundary
   interval, padded clip duration, score evidence, and optional Grad-CAM images.
3. Play or download an individual clip, seek to the event's start in the
   original video, or download the job's ZIP archive.
4. For a normal result, review the full video and score timeline; the clip list
   reports that no anomaly clips were generated.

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

Keep the key in a secret manager or protected environment configuration, not
source control. Camera API requests from loopback are allowed by default.
Requests from other clients require `CAMERA_API_KEY`, sent as the
`X-Camera-API-Key` header; the browser keeps a prompted key only in page memory
and receives an HTTP-only, same-site access cookie. The key itself is not put
in a URL. Flask's
other upload/history APIs do not gain authentication from this camera-specific
guard; do not expose the development server to untrusted networks.

Use the camera management page to add, test, enable/disable, start/stop, and
remove cameras. `MAX_CONCURRENT_CAMERAS` bounds concurrent work; if hardware
cannot keep up, monitor each camera's processing FPS, inference latency, queue
size, and dropped-frame counters and reduce sampling rate or camera count.
Supported RTSP protocols/codecs depend on OpenCV's installed FFmpeg backend.
No webcam, CCTV, or RTSP device compatibility is claimed until tested on the
target machine. No hardware throughput or CPU/RAM benchmark is claimed here.

The Flask dashboard exposes a continuous MJPEG live view, camera status grid,
filters, alert tone/mute control, event list, evidence, optional Grad-CAM, and
event clip playback/download. Streamlit can manage cameras, start/stop them,
view status and event history, and request a one-time preview frame; its
continuous live view is the Flask dashboard. Streamlit makes no duplicate
model copy or inference implementation.

Troubleshooting:

- If credentials cannot be saved, set a valid `CAMERA_CREDENTIALS_KEY` and
  restart Flask.
- If saved credentials cannot be decrypted, restore the original key; do not
  overwrite the camera records.
- If a stream cannot open, confirm the URL, network reachability, codec support,
  and that the OpenCV build includes FFmpeg. Use **Test connection** before
  starting monitoring.
- If camera APIs return a 403 from a non-local client, configure
  `CAMERA_API_KEY` and supply it through the API-key header or browser prompt.
- If dropped frames or inference latency rise, lower each camera's scoring
  cadence or reduce simultaneous cameras; capture and inference rates can differ.
- Streamlit's backend-dependent camera pages need the Flask service running at
  `ANOMOLOY_BACKEND_URL`.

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
No arbitrary server path is returned.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | App health and timestamp |
| `GET` | `/api/system/status` | Model-file presence, cached status, compute device, FFmpeg availability |
| `POST` | `/api/videos/upload` | Validate and store multipart field `file` |
| `POST` | `/api/videos/analyze` | Queue an uploaded `job_id` |
| `GET` | `/api/videos/status/<job_id>` | Read job lifecycle state |
| `GET` | `/api/videos/result/<job_id>` | Read completed scores, threshold, intervals, and media URLs |
| `GET` | `/api/videos/clips/<job_id>` | List detected anomaly events and clip metadata |
| `GET` | `/api/videos/clips/<job_id>/<event_id>` | Stream an extracted anomaly MP4 |
| `GET` | `/api/videos/clips/<job_id>/<event_id>?download=1` | Download one anomaly clip |
| `GET` | `/api/videos/clips/<job_id>/<event_id>/thumbnail` | Read a generated clip thumbnail |
| `GET` | `/api/videos/clips/<job_id>/archive.zip` | Download all anomaly clips for the job |
| `GET` | `/api/videos/history` | List recent analysis records (up to 50) |
| `GET` | `/api/videos/original/<job_id>` | Stream the source video |
| `GET` | `/api/videos/processed/<job_id>` | Stream the processed MP4 |
| `GET` | `/api/videos/processed/<job_id>?download=1` | Download the processed MP4 |
| `GET` | `/api/videos/timeline/<job_id>?max_points=1200` | Return sampled per-frame projected scores; use `start_frame` and `limit` for an exact range |
| `GET` | `/api/videos/explanations/<job_id>/<filename>` | Serve a generated job-scoped Grad-CAM JPEG |
| `DELETE` | `/api/videos/<job_id>` | Delete a non-running job and its associated files |

Live camera APIs:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` / `POST` | `/api/cameras` | List safe camera settings and status / add camera |
| `GET` / `PUT` / `DELETE` | `/api/cameras/<camera_id>` | Read safe settings / update / stop worker and remove camera |
| `POST` | `/api/cameras/<camera_id>/test` | Test source connection and read one frame |
| `POST` | `/api/cameras/<camera_id>/start` | Start a bounded capture worker |
| `POST` | `/api/cameras/<camera_id>/stop` | Stop monitoring and release capture resources |
| `GET` | `/api/live/status` | Read all camera statuses and daily/active counts |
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

Upload example:

```bash
curl -F "file=@input_video.mp4" http://127.0.0.1:5000/api/videos/upload
```

The successful upload response (`201`) includes a UUID `job_id`, sanitized
filename, video duration, width, height, FPS, and status `uploaded`. Start
inference using that ID:

```bash
curl -X POST http://127.0.0.1:5000/api/videos/analyze \
  -H "Content-Type: application/json" \
  -d '{"job_id":"<UUID-from-upload>","explainability":true}'
```

The `explainability` option is optional and defaults to `false`. The request
returns `202 Accepted` with status `queued`. Poll
`GET /api/videos/status/<job_id>` until `completed` or `failed`, then request
`GET /api/videos/result/<job_id>`. A completed result contains `is_anomaly`,
`status`, `anomaly_score`, `threshold`, the `scores` array, `duration`,
`processing_seconds`, `alarm_triggered`, `suspicious_intervals`, and media
URLs. It also contains `anomaly_clips` with `available`, `event_count`,
`events`, and an optional archive URL. Each event reports its ID, original
segment-boundary timestamps, padded clip bounds/duration, maximum and average
scores, threshold, contributing segments, safe media URLs, and any associated
Grad-CAM references. The status response includes the current `progress_stage`.
Duplicate analysis requests return `409`; pending results return `202`.

The existing video upload/history APIs have no authentication or multi-tenant
access control. Camera APIs are restricted to loopback by default; non-loopback
camera access requires `CAMERA_API_KEY`. Neither mechanism substitutes for
production authentication, authorization, TLS, or deployment hardening.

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

## Tests and verification

Install test dependencies and run the complete suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Most recent recorded run: **67 passed, 0 skipped**, with 14 upstream
Matplotlib/PyParsing deprecation warnings. Coverage includes Flask pages/APIs,
upload validation, SQLite job/history operations, synthetic video processing,
model/checkpoint loading, threshold behavior, output generation, FFmpeg/audio,
training/evaluation smoke tests, XAI feature-to-segment mapping and optional
failure behavior, temporal event grouping/merging, duration and boundary
handling, duplicate padded-clip prevention, FFmpeg extraction with and without
audio, playable output metadata, ZIP/media API access, XAI clip links, job
deletion cleanup, existing inference compatibility, camera credential
encryption/redaction, live score preprocessing and persistence, event
recording/playback, API access control, bounded queues, independent camera
workers, failure isolation, shutdown/cleanup, and optional live Grad-CAM input.

A real CPU run with the local C3D and detector produced 32 finite segment
scores, 195 projected frame scores, and eight Grad-CAM overlays; the source
video remained unchanged. The Flask upload-to-result path was exercised with
those weights, and the result page rendered the XAI timeline and overlays.

The actual `input_video.mp4` was also uploaded through Flask and analyzed by the
real background job with XAI enabled. It is a 6.5-second, 195-frame,
320×240/30-FPS sample. The existing model classified it as abnormal and
returned 32 scores (threshold `0.05`); one event comprised 19 contributing
segments with model-boundary times `0.00–5.891s`. The configured 3-second
padding was clamped to the source duration, so this short sample's single clip
spanned `0.00–6.50s` rather than shortening it. The generated clip decoded as
195 frames, retained the source audio, and its first-frame mean differed from
the corresponding source frame by `0.08` intensity units. The ZIP contained
that clip, eight event-associated Grad-CAM overlays were returned, and the
original file hash remained unchanged. The result page displayed the clip card,
score metadata, and XAI evidence; the thumbnail endpoint returned JPEG data.
Responsive layout was checked at a 360-pixel viewport without horizontal
overflow. This sample has no verified label, so it supports pipeline/playback
verification only—not a detection-accuracy conclusion. CUDA was unavailable,
and the exact pinned dependency set was not recreated during this verification.

A separate local webcam smoke test used camera device index `0` with the actual
C3D and detector weights. On an 11th Gen Intel Core i5-11320H (8 logical CPUs,
CUDA unavailable), it captured 233 frames and scored 3 clips; the short
startup-inclusive rate was 0.292 scored clips/sec, the last measured inference
latency was 1,297 ms, and end-to-end delay was 1,516 ms. Four queued samples
were dropped. Process CPU averaged 121.8% (peak 230.1%) and RSS averaged
444.1 MiB (peak 715.6 MiB) during this short run. A threshold of `1.0` was used
to avoid generating test alerts. These observations are a smoke test, not a
performance benchmark or a guarantee of real-time performance; in particular,
the measured CPU rate did not sustain the configured 1-score/sec cadence.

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
  audio. Streamlit can request preview stills, while continuous MJPEG playback
  is available in Flask.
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
- Streamlit's embedded original-video player can seek only to whole seconds in
  the pinned Streamlit version; the event metadata retains its finer
  segment-boundary timestamp.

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
