# Phase 2.1: Real-Video End-to-End Validation

**Audit date:** 2026-12-06
**Scope:** Flask upload/inference, temporal intervals, representative evidence, incident explanations/reports, deletion, and reliability/security checks. No model training was run.

## Outcome

The real-video Flask workflow completed successfully on CPU. Direct inference and the Flask workflow produced matching 32-segment scores, threshold, and anomaly flag. Evidence and the downloadable report matched the result data.

The audit also reproduced a Windows file-lock deletion defect. Deletion now cleans files before removing the database record in one SQLite transaction. If an open download prevents cleanup, the API reports failure and preserves the record so deletion can be retried.

Two limitations remain: inference jobs are submitted together but processed serially, and the application has no per-user authorization layer.

## Real-video run

The source was [`input_video.mp4`](../input_video.mp4). It was processed through the Flask test client because the shared browser page was disconnected and port 5031 had no server listening. This validates the upload/API workflow, not a live-browser visual session.

| Property | Observation |
|---|---:|
| File size | 709,468 bytes |
| Duration | 6.5 seconds |
| Resolution | 320 × 240 |
| Frame rate | 30 FPS |
| Model output | Anomalous; this is a model prediction, not independently verified ground truth |
| Segment scores | 32 |
| Anomaly score | 0.0681380107998848 |
| Existing threshold | 0.05 |
| Localized intervals | 2 |
| Representative evidence | 12 frames |
| Event classifier | Unclassified; checkpoint deliberately disabled |

Intervals were bounded by the 6.5-second duration:

| Start–end (seconds) | Segment indexes |
|---|---|
| 0.000–3.047 | 0–10, 13–14 |
| 4.672–5.891 | 23–28 |

Every evidence response returned a non-empty JPEG that OpenCV decoded. All 12 reported frame timestamps agreed with `frame_index / FPS` to millisecond rounding. The JSON report endpoint returned HTTP 200; its scores, threshold, and intervals matched the displayed result, and it contained no absolute project or temporary-storage paths.

### Score and resource checks

- The existing detector was run directly on the same input and then through Flask. The 32 score values matched within `1e-8`; threshold and anomaly flag matched. The unchanged result builder defines the overall score as the maximum segment score, which matched at `0.0681380107998848`.
- SHA-256 hashes of the C3D and binary detector checkpoints were unchanged before and after the run.
- Flask job processing: **6.875 s** (base detection: **5.734 s**; optional enrichment: **1.141 s**).
- Representative-frame extraction: **0.109 s**. End-to-end upload-to-result wall time: **7.047 s**.
- Peak process RSS observed: **835.7 MiB**; lowest sampled system-available memory: **130 MiB**. These measurements indicate substantial memory pressure.
- CUDA was unavailable (`torch.cuda.is_available() == False`); GPU memory was therefore not measurable. The run exercised CPU fallback.

The scoring pass reads the source video sequentially; annotated-video generation performs its own source-frame pass. Evidence extraction opens one capture and seeks to selected frames (up to the configured cap), rather than rerunning C3D inference. Existing clip generation and optional explainability can add further media processing.

## Reliability and condition matrix

| Scenario | Result | Evidence |
|---|---|---|
| Real video, detector flags anomaly | Pass | Full Flask upload, inference, 32 scores, intervals, evidence, explanations, report download |
| Same input processed directly and through Flask | Pass | Score vector, threshold, and anomaly flag match |
| No detected anomaly | Pass (synthetic) | Localizer returns no intervals when the detector flag is false |
| Very short video | Pass (synthetic) | Two-frame source; evidence selection remains within the source frames |
| Long-duration video | Pass (synthetic) | 300 seconds, 600 frames at 2 FPS; evidence timestamp and interval remain bounded |
| Different frame rates/resolutions | Pass (synthetic) | 5 FPS landscape and 30 FPS portrait samples; source dimensions retained |
| Corrupt/unreadable upload | Pass (synthetic) | Upload validation rejects corrupt bytes; evidence decoding rejects corrupt media |
| Optional event classifier unavailable | Pass | Real run remained complete and returned `unclassified` |
| Report write failure | Pass (simulated I/O error) | Detector result remains completed; report is marked unavailable and endpoint returns 404 |
| Missing evidence directory | Pass | Evidence/report endpoints return 404; job can still be deleted |
| Two jobs submitted together | Pass for isolation; serialized | Both jobs complete with job-specific report/evidence URLs and no artifact collision |
| Open report/evidence during deletion | Pass after fix | First delete returns 500 and preserves the job; after closing streams, retry deletes all job files and the record |
| Upload filename/path traversal | Pass | Existing validation sanitizes filenames; report/evidence routes validate job IDs and allowlisted filenames |
| Large-file stress | Not run | Upload ceiling is 200 MiB; no near-limit video was available for a stress run |

The application’s analysis executor has one worker. Simultaneous submissions are safely queued, not run as parallel inference. This was retained because this environment had no CUDA and low available memory; true parallel inference remains unverified and is not claimed.

## Security and limitations

- Report and evidence paths are derived from the validated job record; evidence filenames must match the record’s allowlist and expected format. Traversal attempts return not found.
- Upload filenames are sanitized before they are stored.
- **There is no user/session ownership check in the current application.** A caller who knows a valid job UUID can request that job’s resources. UUID validation and path containment prevent path traversal, but do not provide multi-user authorization or tenant isolation.
- The real sample had no independent ground-truth label. “Anomalous” above reports the detector’s output only; it is not a claim about the video’s verified contents.
- Long-duration and varied-resolution cases used synthetic videos. No near-200-MiB input, actual disk-full condition, GPU run, or true parallel model inference was exercised.
- Temporal boundaries remain segment-level estimates from the detector’s fixed 32 scores, not frame-accurate event boundaries.

## Changes and automated validation

The deletion reliability fix is in [`video_service.py`](../backend/services/video_service.py) and [`video_routes.py`](../backend/routes/video_routes.py). Regression coverage was added in [`test_flask_app.py`](../tests/test_flask_app.py) and [`test_temporal_localization.py`](../tests/test_temporal_localization.py), including open-file deletion retry, report-write failure, missing evidence, simultaneous submissions, report/result parity, varying FPS/resolution, and long-duration timestamps.

Final validation:

- Full test suite: **121 passed**, with 14 dependency deprecation warnings.
- `git diff --check`: passed.
