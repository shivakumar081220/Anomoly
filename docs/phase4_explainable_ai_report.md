# Phase 4 — Explainable AI and Evidence Visualization

## Scope and architecture inspected

The existing application already provides a Flask/Jinja results page, owner-scoped analysis and artifact routes, the 32-segment anomaly score timeline, temporal localization, representative evidence frames, optional event classification, Grad-CAM artifacts, and JSON incident reports. This phase extends those existing paths rather than adding a second inference or reporting pipeline.

The inference scores, classification threshold, C3D detector, model checkpoints, localization algorithm, and evidence-selection algorithm were not changed. The frame-level explainability timeline remains a projection of the existing segment scores onto decoded frames; it is not presented as an independent frame-level prediction.

## Changes

- Added a results summary for the detector decision, peak and mean observed scores, interval and evidence counts, optional event-category availability, and limitations. The mean is shown only when actual finite segment scores are available and is not described as a probability.
- Made interval rows keyboard-accessible controls that seek the original video. Timeline and evidence selection highlight the corresponding interval and representative evidence card. Timeline point selection now seeks to the segment midpoint represented by the displayed score.
- Added evidence-frame loading and error feedback, interval timestamps, segment scores, and a factual note describing how frames are sampled. The note does not claim that a frame proves an event or its cause.
- Added a playback fallback message when either source or annotated video cannot be played.
- Extended incident JSON reports additively with an analysis ID/date, detection summary, peak and mean segment scores, detected interval count, and a human-review disclaimer. Existing scores, threshold, interval data, evidence references, model checkpoint basenames, and limitations remain available.
- Validated stored frame-timeline array shape and returned score values. Corrupt, empty, non-numeric, complex, or non-finite timeline data now returns a sanitized `500 timeline_unavailable` response instead of being mistaken for a request-range error.

## Files changed

- `backend/templates/results.html`
- `backend/static/css/dashboard.css`
- `backend/static/css/responsive.css`
- `backend/static/js/charts.js`
- `backend/static/js/results.js`
- `backend/services/incident_report_service.py`
- `backend/services/explainability_service.py`
- `backend/routes/video_routes.py`
- `tests/test_temporal_localization.py`
- `tests/test_flask_app.py`
- `docs/phase4_explainable_ai_report.md`

No new API endpoint was added. The existing authenticated `/api/videos/timeline/<job_id>` route continues to resolve an analysis through its owner-scoped lookup. Existing report and evidence routes remain in place; cross-user denial and report-download authorization are covered by the existing Flask tests.

## Verification performed

| Check | Result |
|---|---|
| `python -m pytest -q` | **136 passed, 1 skipped**, 14 third-party deprecation warnings, 107.89 seconds |
| Focused report and timeline regressions | **2 passed**; the full suite above also includes report fields, corrupted/invalid timeline data, and existing ownership tests |
| Python compilation (`compileall` for backend, tests, and entry-point scripts) | Passed |
| JavaScript syntax (`node --check` for `backend/static/js/*.js`) | Passed; 10 files checked |
| `git diff --check` | Passed |
| `python AD_live_perdiction.py --help` | Passed; legacy command-line entry point loads |
| Model/scoring baseline comparison | SHA-256 values matched the pre-edit baseline for `c3d.pickle`, `exps/models/epoch_80000.pt`, `backend/core/inference.py`, `backend/inference.py`, and `backend/services/output_service.py` |

The results page was not exercised in a browser, and no screenshot is available. The repository has no `package.json` or frontend build script; its HTML, CSS, and JavaScript are served directly by Flask. A Python-source search found no Streamlit entry point in this checkout, so a Streamlit startup check was not possible. The Flask application and route behavior were exercised through the passing Flask test suite; `python run.py` was not started as a live server during this verification.

## API behavior and security

- No new endpoints, authentication mechanisms, or storage paths were introduced.
- The timeline endpoint continues to use the existing authenticated analysis lookup and owner scoping.
- Invalid query ranges retain their existing `400` response; missing timelines retain their existing `404` response. Invalid stored timeline data returns a generic `500` API error without exposing a storage path.
- The JSON report continues to expose checkpoint basenames rather than absolute paths. The existing report download and artifact ownership tests passed.

## Limitations and not implemented

- Interval boundaries remain approximate temporal segment boundaries, not frame-accurate event boundaries.
- Frame-timeline values remain projected segment scores. Grad-CAM and optional event classification remain separate evidence/enrichment outputs, not proof of cause, responsibility, or a calibrated probability.
- No new detection model, event label, confidence value, evidence image, endpoint, frontend framework, or dependency was added.
- Browser-based visual testing and a frontend build were unavailable in this repository/session; both are explicitly unverified.
