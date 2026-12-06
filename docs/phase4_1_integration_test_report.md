# Phase 4.1 Integration Test Report

## Scope and environment

Verified the Flask upload-to-results workflow, results UI, report response, malformed-data handling, and cross-user ownership using the existing application and a single sample analysis. No detector, C3D, score, threshold, or model-weight changes were made. The application ran locally on Windows with Python 3.10, Flask's development server bound to `127.0.0.1:5031`, an isolated SQLite database/storage directory, and a generated development-only secret key.

The permitted sample was `input_video.mp4` (709,468 bytes; 6.5 seconds; 320×240; 30 FPS). Exactly one inference job was run. The server reported CPU execution; no GPU or live-camera test was performed.

## Workflow and HTTP results

| Action | Observed result |
|---|---|
| Health endpoint | `GET /api/health` → 200 |
| Login and registration pages | `GET /login`, `GET /register` → 200 |
| Test-account registration and login | `POST /register`, `POST /login` → 302 redirects |
| Dashboard and upload page | `GET /dashboard`, `GET /analyze` → 200 |
| Static CSS and JavaScript | 200 on uncached requests; 304 on browser cache revalidation |
| Video upload | `POST /api/videos/upload` → 201; 470 ms observed |
| Analysis submission and polling | `POST /api/videos/analyze` → 202; status polling → 200, completed |
| Results page and result API | `GET /results/<id>`, `GET /api/videos/result/<id>` → 200 |
| Evidence frames | 12 of 12 images loaded; image API responses → 200 |
| Source and processed video | Both decoded in the browser (`readyState=4`); range requests → 206 |
| Incident report | Report API → 200, `application/json`, attachment disposition, 17,437-byte body; 27 ms observed |
| Invalid analysis ID | `GET /api/videos/result/not-a-valid-id` → 400, `invalid_job_id` |

Chart.js loaded and rendered 32 observed score samples. The displayed threshold was `0.05`; the sample's peak observed score was `0.068138`, with intervals at approximately `0.000–3.047s` and `4.672–5.891s`. These are observations from this sample, not expected detections or a correctness label. The optional event classifier was unavailable and the page showed “Unknown / Unclassified”/“Unavailable.”

Selecting the second interval sought the original video to `4.672s` and highlighted that interval. Selecting an evidence card sought to its timestamp (`0.100s`) and synchronized the selection. A real browser screenshot was captured during verification; it was not added to the repository.

The report route returned the expected attachment header and its JSON body contained the test analysis data. The browser automation's wait for a download event timed out after 15 seconds, so a saved-file download through the browser UI was not independently confirmed; the endpoint response and attachment headers were verified directly.

## Authentication and ownership checks

Two independent test accounts were created in the isolated database. Account B's dashboard showed zero analyses. With B authenticated, requests for A's results page, status, result, original video, processed video, report, and evidence frame all returned 404. The inspected responses did not contain the isolated storage path or source filename.

Unauthenticated API requests for result, report, and evidence returned 401. Navigating to A's results page while signed out ended at the login page. Logout invalidated the browser session. No ownership checks were weakened.

## Missing and malformed data

- Temporarily moving the isolated source video and one evidence JPEG made their endpoints return 404. The results page remained available and displayed the existing source-video fallback and “Frame image is unavailable” state. Both files were restored.
- An empty score array displayed zero samples, an unavailable mean, and a timeline-unavailable message without breaking the page.
- A malformed interval timestamp originally caused the results view to report a JavaScript `toFixed` error. The UI now omits invalid intervals, displays a warning, and retains valid intervals and the rest of the analysis.
- A non-finite score originally caused the API to emit non-standard JSON containing `NaN`; the browser could not parse it. The API now returns a safe 500 JSON error (`invalid_result`), and the UI presents the message “Stored anomaly score data is malformed.”

The two confirmed malformed-data defects were fixed without changing prediction behavior. Regression coverage was added for interval normalization and non-finite score API responses.

## Performance observations

| Measurement | Observed |
|---|---:|
| Upload of 709,468-byte sample | 470 ms |
| Inference processing | 12.34 s total; 10.59 s base pipeline; 1.75 s optional enrichment |
| Warm results-page reload | 1.685 s wall-clock; 121 ms navigation load event |
| Incident-report response | 27 ms |
| Process memory after inference | 493.4 MiB working set; 833.5 MiB peak working set; 1,032.7 MiB private memory |

These are single-run local observations, not benchmarks. The environment used CPU inference; GPU memory was not available to measure. No concurrent inference jobs were run.

## Automated and test-client validation

- `python -m pytest -q` — **136 passed, 1 skipped, 14 third-party deprecation warnings** (146.14 s).
- Targeted lifecycle/ownership selection — **2 passed, 21 deselected**.
- `node --test tests\test_result_helpers.js` — **2 passed**.
- `node --check` — **11 JavaScript files passed**.
- `python -m compileall -q -f backend tests app.py run.py` — passed; bytecode cache was directed outside the repository.
- `git diff --check` — passed.
- No `package.json` or frontend build script is present, so a separate frontend build was not available or run.

The full pytest suite includes Flask test-client coverage for analysis lifecycle, ownership, report/evidence access, and malformed timeline cases. Browser observations above are separate from those test-client results.

## Defects fixed and files changed

1. Invalid temporal interval timestamps could abort results rendering with a JavaScript type error. Added interval filtering and a user-visible warning while preserving valid intervals.
2. Non-finite stored anomaly scores could produce invalid JSON. The result API now rejects those stored scores with an explicit, path-free JSON error.

Files changed for this phase:

- `backend/routes/prediction_routes.py`
- `backend/static/js/results.js`
- `backend/static/js/result_helpers.js`
- `backend/templates/results.html`
- `tests/test_flask_app.py`
- `tests/test_result_helpers.js`
- `docs/phase4_1_integration_test_report.md`

No model-weight files appear in this phase's changes. README and application entry points were not modified.

## Limitations and reproduction

Only the existing 6.5-second sample and one CPU inference run were exercised. Actual browser download-event handling, GPU performance, live cameras, and large/long-form video performance remain unverified. The browser download endpoint itself returned a successful attachment response.

From the repository root, an isolated local server can be started in PowerShell with:

```powershell
$env:APP_ENV = 'development'
$env:FLASK_HOST = '127.0.0.1'
$env:FLASK_PORT = '5031'
$env:FLASK_SECRET_KEY = [guid]::NewGuid().ToString('N')
$env:VIDEO_STORAGE_DIR = Join-Path $PWD 'storage\phase4_1'
$env:VIDEO_DATABASE_PATH = Join-Path $env:VIDEO_STORAGE_DIR 'history.sqlite3'
python run.py
```

Validation commands:

```powershell
python -m pytest -q
node --test tests\test_result_helpers.js
Get-ChildItem backend\static\js\*.js | ForEach-Object { node --check $_.FullName }
$env:PYTHONPYCACHEPREFIX = Join-Path $env:TEMP 'anomoly-phase4_1-pycache'
python -m compileall -q -f backend tests app.py run.py
git diff --check
```
