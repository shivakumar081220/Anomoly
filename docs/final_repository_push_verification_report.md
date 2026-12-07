# Final Repository Push Verification Report

**Audit date:** 2026-12-06
**Repository:** `https://github.com/shivakumar081220/Anomoly.git`
**Audited branch:** `chore/phase4-clean-sync`

> This was a read-only audit except for creating this requested report in the
> isolated branch worktree. The report is intentionally untracked and was not
> committed or pushed. No source, model, dataset, branch history, or remote
> files were changed. `git fetch --all --prune` updated remote-tracking refs.

## Executive summary

| Check | Status | Result |
|---|---|---|
| Local/remote clean branch synchronization | VERIFIED | `chore/phase4-clean-sync` equals `origin/chore/phase4-clean-sync` (`0` behind, `0` ahead). |
| Reported synchronization commits | VERIFIED | Both `cc915db` and `35c9b92` are ancestors of the remote branch. |
| Required Flask/C3D application files | VERIFIED | Required files, templates, static assets, routes, tests, and default model checkpoints are present in the remote tree. |
| Dataset changes in the clean-branch diff | VERIFIED | No paths under `dataset/` occur in the 75-path diff against `origin/main`. |
| Optional weights | EXCLUDED / NEEDS REVIEW | Local object/activity weights are ignored and not on GitHub; the event-classifier checkpoint is absent. These features have unavailable fallbacks. |
| Documentation and legacy UI consistency | NEEDS REVIEW | `docs/architecture.md` contains stale entry-point/deletion claims; legacy Streamlit camera API configuration is incompatible with current Flask config. |
| Available automated tests | VERIFIED | 142 Python tests passed, 1 skipped; 2 JavaScript tests passed; compilation and committed-diff checks passed. |
| Original `main` | VERIFIED | HEAD remains `b13efa140caff695583eb944aeacc8528e62d95f`; its existing divergence and dirty worktree remain. |

The clean development branch is synchronized with GitHub. The local `main`
branch is not: it remains 4 commits ahead and 28 behind `origin/main`, with
pre-existing local changes. Use the clean branch for continued development.

## GitHub state and file inventory

- Remote baseline `origin/main`: `0168327600a614092cb83ad205739fbeb5e04ef7`.
- Remote clean-branch tip: `35c9b92e67a3e16173e84330ab9a15d5b1e6a42d`
  (`docs: record phase 4.2 clean sync verification`).
- Primary code/documentation commit:
  `cc915db2c5165c30cef68258c796ee9672fc2785`
  (`chore: sync completed phases 3 and 4`).
- `git rev-list --left-right --count origin/chore/phase4-clean-sync chore/phase4-clean-sync`
  returned `0 0`; `git diff --exit-code` between them returned success.
- The clean branch is 2 commits ahead and 0 behind `origin/main`.
- The committed difference from `origin/main` is 75 paths: 38 additions and
  37 modifications, with no deletions.

The enumerated remote tree contains **226,120 tracked paths**. Counts by top
level are:

| Path | Tracked files |
|---|---:|
| `dataset/` | 225,952 |
| `backend/` | 77 |
| `exps/` | 26 |
| `tests/` | 12 |
| `docs/` | 7 |
| `training/` | 7 |
| `utils/` | 7 |
| `network/` | 5 |
| `storage/` | 3 |
| Repository root | 24 |

This count includes the existing upstream dataset baseline. The clean-branch
change set adds or modifies **zero** dataset paths. The complete tracked-path
inventory is reproducible with:

```powershell
git ls-tree -r --name-only origin/chore/phase4-clean-sync
```

### Paths committed in the clean branch

The exact 75 changed paths are grouped below.

**Added**

```text
.env.example
backend/core/event_classifier_model.py
backend/database.py
backend/routes/auth_routes.py
backend/routes/responses.py
backend/services/activity_classification_service.py
backend/services/auth_service.py
backend/services/event_classification_service.py
backend/services/incident_report_service.py
backend/services/object_detection_service.py
backend/services/temporal_localization_service.py
backend/static/js/auth.js
backend/static/js/result_helpers.js
backend/templates/account.html
backend/templates/login.html
backend/templates/register.html
backend/utils/auth.py
docs/architecture.md
docs/git_repository_audit_report.md
docs/phase2_1_validation_report.md
docs/phase3_1_security_audit_report.md
docs/phase4_1_integration_test_report.md
docs/phase4_2_clean_git_sync_report.md
docs/phase4_explainable_ai_report.md
requirements-datasets.txt
tests/test_auth.py
tests/test_dataset_access.py
tests/test_event_classifier.py
tests/test_optional_models.py
tests/test_result_helpers.js
tests/test_temporal_localization.py
training/__init__.py
training/dataset_access.py
training/dataset_downloader.py
training/dataset_inspector.py
training/evaluate_event_classifier.py
training/event_classifier_data.py
training/train_event_classifier.py
```

**Modified**

```text
.gitignore
README.md
backend/app.py
backend/config.py
backend/inference.py
backend/routes/live_routes.py
backend/routes/main_routes.py
backend/routes/prediction_routes.py
backend/routes/video_routes.py
backend/services/camera_service.py
backend/services/explainability_service.py
backend/services/inference_service.py
backend/services/live_monitor_service.py
backend/services/video_service.py
backend/static/css/dashboard.css
backend/static/css/responsive.css
backend/static/css/style.css
backend/static/js/camera-api.js
backend/static/js/charts.js
backend/static/js/main.js
backend/static/js/results.js
backend/static/js/upload.js
backend/templates/analyze.html
backend/templates/base.html
backend/templates/dashboard.html
backend/templates/history.html
backend/templates/results.html
network/TorchUtils.py
network/c3d.py
run.py
tests/test_flask_app.py
tests/test_inference.py
tests/test_live_monitoring.py
utils/callbacks.py
utils/load_model.py
utils/transforms_video.py
utils/utils.py
```

### Original `main` worktree inventory

At audit time, local `main` remained at the original HEAD and had 28,228
modified tracked paths (28,188 under `dataset/`), 6 tracked deletions, and 38
untracked files. These are local-only changes and were not cleared or
transferred wholesale.

The 38 untracked paths were:

```text
.env.example
backend/core/event_classifier_model.py
backend/database.py
backend/routes/auth_routes.py
backend/routes/responses.py
backend/services/activity_classification_service.py
backend/services/auth_service.py
backend/services/event_classification_service.py
backend/services/incident_report_service.py
backend/services/object_detection_service.py
backend/services/temporal_localization_service.py
backend/static/js/auth.js
backend/static/js/result_helpers.js
backend/templates/account.html
backend/templates/login.html
backend/templates/register.html
backend/utils/auth.py
docs/architecture.md
docs/git_repository_audit_report.md
docs/phase2_1_validation_report.md
docs/phase3_1_security_audit_report.md
docs/phase4_1_integration_test_report.md
docs/phase4_explainable_ai_report.md
project_structure.txt
requirements-datasets.txt
tests/test_auth.py
tests/test_dataset_access.py
tests/test_event_classifier.py
tests/test_optional_models.py
tests/test_result_helpers.js
tests/test_temporal_localization.py
training/__init__.py
training/dataset_access.py
training/dataset_downloader.py
training/dataset_inspector.py
training/evaluate_event_classifier.py
training/event_classifier_data.py
training/train_event_classifier.py
```

The 37 source, test, configuration, and documentation files other than
`project_structure.txt` are present on the clean branch. The
35,700,133-byte `project_structure.txt` was excluded as a generated listing.

Other non-dataset local `main` modifications that were intentionally not
transferred:

| Path | Status / reason |
|---|---|
| `.gitattributes` | Local version removes the upstream C3D Git LFS rule; upstream version was retained. |
| `app.py` | Local Flask-only replacement was not transferred; upstream Streamlit script was retained. |
| `requirements.txt` | Local edit removed `requests` and `streamlit`; the clean branch retains the upstream dependencies. |
| `backend/__pycache__/inference.cpython-310.pyc` | Generated bytecode; excluded. |

The six local deletions were also not transferred. Their upstream versions
remain in the remote branch:

```text
backend/__pycache__/inference.cpython-312.pyc
backend/__pycache__/inference.cpython-39.pyc
backend/services/preprocessing_service.py
backend/utils/video_utils.py
start.py
tests/test_start.py
```

### Ignored local files and intentionally excluded runtime data

The original worktree contains 29,912 ignored, untracked files:

| Area | Count | Approximate size / reason |
|---|---:|---|
| `venv/` | 29,732 | 1.58 GB Python environment; excluded. |
| `storage/` | 48 | 16.0 MB local database, uploads, processed videos, clips, and explanations; excluded. |
| Python caches under `backend/`, `tests/`, `utils/`, `network/`, `training/`, and root | 121 | Generated bytecode; excluded. |
| `.pytest_cache/` | 5 | Test cache; excluded. |
| `models/` | 6 | Optional local model weights and experiment metadata; not pushed. |

No `.env` file was present in either worktree. The tracked `.env.example`
contains blank secrets. The local-only model paths are:

| Local file | Size | GitHub status |
|---|---:|---|
| `models/object_detection/ssdlite320_mobilenet_v3_large_coco.pth` | 14,071,603 bytes | Ignored by `.gitignore`; not tracked. |
| `models/activity/mc3_18_kinetics400.pth` | 46,861,345 bytes | Ignored by `.gitignore`; not tracked. |
| `models/event_classifier/event_classifier.pt` | — | Not present locally or on GitHub; optional trained checkpoint. |
| `models/event_classifier/experiments/phase1-selected-samples-preflight-exact-selection/dataset_report.json` | 6,437 bytes | Local ignored experiment metadata. |
| `models/event_classifier/experiments/phase1-selected-samples-preflight-exact-selection/experiment_config.json` | 1,441 bytes | Local ignored experiment metadata. |
| `models/event_classifier/experiments/phase1-selected-samples-preflight/dataset_report.json` | 5,916 bytes | Local ignored experiment metadata. |
| `models/event_classifier/experiments/phase1-selected-samples-preflight/experiment_config.json` | 1,303 bytes | Local ignored experiment metadata. |

The object/activity/event-classification services handle absent optional
weights by returning an unavailable/unclassified result. A fresh clone will
not have the two local optional weights; decide separately whether/how to
distribute them. No model files were changed or uploaded in this audit.

## Phase verification

| Phase | Status | Evidence on remote branch |
|---|---|---|
| Phase 3 — authentication and ownership | VERIFIED | Registration/login/logout routes; Werkzeug `scrypt` password hashing; signed sessions; CSRF checks; SQLite `auth_rate_limits`; `owner_id` columns and owner-scoped analysis/camera/event operations; `tests/test_auth.py` and ownership cases in `tests/test_flask_app.py`/`tests/test_live_monitoring.py`. |
| Phase 3.1 — camera SSRF controls | VERIFIED | `camera_service.py` validates literal allowlisted IPs and ports, rejects hostnames and disallowed address classes, and validates before camera operations. Regression coverage is in `tests/test_live_monitoring.py`; `docs/phase3_1_security_audit_report.md` is present. |
| Phase 4 — explainable results | VERIFIED | Explainability, score summary, interval localization, evidence extraction, video synchronization, report generation, and malformed timeline handling are represented in services, routes, templates, JavaScript, and tests. |
| Phase 4.1 — integration | VERIFIED | `docs/phase4_1_integration_test_report.md` and upload/results/evidence/report/ownership/malformed-data tests are present. The report records earlier HTTP/browser checks and notes its browser download-event timeout. |
| Phase 4.2 — synchronization | VERIFIED | Both reported commits are on the remote branch; clean-branch diff is 75 paths with no dataset/model paths; original `main` was not rewritten. |

The current automated suite exercises the Flask test client and service
behavior. This audit did not repeat a live browser session, a camera capture,
or a real-video inference run.

## Structure, documentation, and dependencies

- The remote tree has 15 Flask templates and 16 static files under
  `backend/templates/` and `backend/static/`. Route tests load the principal
  pages; Markdown relative links checked in `README.md` and `docs/` resolved.
- The Flask application factory is `backend/app.py`; `run.py` starts the
  Flask server. `start.py` is also present and starts Flask and Streamlit.
  The root `app.py` is the legacy Streamlit application. No `package.json`,
  React, Vue, or separate frontend build system is present.
- `requirements.txt` declares the core runtime stack; `requirements-dev.txt`
  adds pytest, `requirements-gui.txt` adds PyQt5, and
  `requirements-datasets.txt` adds KaggleHub. Pylance import analysis found no
  unresolved imported module names.
- The active test interpreter is Python 3.10.9, but its installed versions
  differ from the repository pins (for example NumPy 2.1.1 vs 1.23.5,
  PyTorch 2.10.0 vs 1.13.1, and torchvision 0.25.0 vs 0.14.1). Tests passing
  here does not certify the exact pinned environment.
- `python -m pip check` returned an environment warning:
  `xgboost 1.4.2 is not supported on this platform`. XGBoost is not imported
  by the project and is not declared in the project requirements.

**NEEDS REVIEW — documentation drift:** `docs/architecture.md` calls root
`app.py` a Flask WSGI import and says `backend/services/preprocessing_service.py`,
`backend/utils/video_utils.py`, `start.py`, and `tests/test_start.py` were
removed. In the actual GitHub tree, root `app.py` is Streamlit and all four
listed files are present. `docs/phase4_explainable_ai_report.md` also says no
Streamlit entry point exists; that statement describes an earlier checkout
and is stale relative to this branch. These are documentation inconsistencies,
not missing application files.

**NEEDS REVIEW — legacy Streamlit camera integration:** `start.py` launches
the legacy Streamlit UI. Its camera API helper in `app.py` references
`Config.STREAMLIT_BACKEND_URL` and `Config.CAMERA_API_KEY`, neither of which
exists on the current `backend.config.Config`. Its `requests` calls also do
not forward the Flask session or CSRF token. The current Flask camera APIs
are authenticated and owner-scoped. The primary Flask UI remains covered by
tests, but the Streamlit camera-management/live-monitoring workflow is not
compatible as currently configured and was not live-tested.

## Model, LFS, dataset, and secret checks

- `c3d.pickle` is tracked as a 134-byte Git LFS pointer with object SHA-256
  `c90b00254cbaa226d452e1c8bcc08f771cdc7a84e03991a96a58790cc308962b` and
  declared size 244,863,781 bytes. The local object hash matches. A
  `git lfs fetch --dry-run --refetch` against the remote branch advertised this
  object without downloading it.
- The default detector checkpoint
  `exps/models/epoch_80000.pt` is present as a normal Git blob (8,460,133
  bytes). Six other checkpoints under `exps/models/` are also tracked.
  `backend/rename.wav` is present.
- `.gitattributes` retains LFS rules for `c3d.pickle` and `dataset/**`.
  There are no changes to `.gitattributes`, C3D, detector checkpoints, or
  dataset paths in the clean-branch diff.
- The remote branch already tracks 225,952 paths under `dataset/`; this is
  upstream baseline content, not a change from the clean synchronization.
- The tracked remote root also contains `input_video.mp4` (709,468 bytes),
  `anomaly_result_final.mp4` (394,688 bytes), and `log.log` (4,901 bytes).
  They were not changed in the clean-branch commits. Their continued
  retention as sample/generated/runtime-like assets should be reviewed
  separately; this audit did not remove tracked files.
- `dataset/train/t` is a two-byte tracked blob whose raw worktree hash
  `d00491fd7e5bb6fa28c517a0bb32b8b506539d4d` matches the remote tree blob.
  However, `.gitattributes` applies `filter=lfs` to it, `git lfs pointer
  --check` reports it is not an LFS pointer, and the clean worktree still shows
  `M dataset/train/t`. This is a filter/status discrepancy, not a committed
  data change; the file was not staged or modified.
- A common credential-pattern scan of the committed diff found no matches.
  This is not a full secret-scanning certification.

## Tests and checks run

| Command/check | Result |
|---|---|
| `python -m pytest -q -p no:cacheprovider -rs` | **142 passed, 1 skipped**, 14 third-party deprecation warnings. The skip is the directory-symlink test; symlinks are unavailable on this host. |
| `node --test tests/test_result_helpers.js` | **2 passed**. |
| `python -m compileall -q backend training` | Passed; bytecode output was directed outside the repository. |
| `git diff --check origin/main...HEAD` | Passed. |
| Pylance workspace import analysis | No unresolved module names reported. |
| `python -m pip check` | Not clean: unrelated installed `xgboost 1.4.2` reports unsupported on this platform. |
| Browser, camera, and live inference during this audit | Not run. Earlier Phase 4.1 browser measurements are recorded in its report; its browser download-event wait timed out. |

## Missing, excluded, and manual-review items

**MISSING — required core files:** None identified. The Flask application,
required source modules, templates/static assets, base requirements, default
C3D LFS object, and default detector checkpoint are present on GitHub.

**MISSING — optional model artifact:** `models/event_classifier/event_classifier.pt`
is not present locally or remotely. Optional activity/object weights are local
but ignored and not remotely available:
`models/activity/mc3_18_kinetics400.pth` and
`models/object_detection/ssdlite320_mobilenet_v3_large_coco.pth`.

**EXCLUDED — local generated/private/runtime content:** `project_structure.txt`,
`venv/`, ignored Python/test caches, `storage/` uploads/processed/clips/
explanations and SQLite database, ignored `models/` files listed above, and
all local dataset modifications. No `.env` file was present.

**NEEDS REVIEW — exact paths:** `docs/architecture.md`,
`docs/phase4_explainable_ai_report.md`, root `app.py` and its camera API
helpers, `start.py`, the two local optional `.pth` weights and four event
experiment JSON files, the absent optional event checkpoint, and the already
tracked root assets `log.log`, `input_video.mp4`, and `anomaly_result_final.mp4`.
Also review the `dataset/train/t` LFS attribute inconsistency if a clean
worktree status is required.

The local `main` branch remains behind and ahead of `origin/main` and must not
be treated as synchronized. The remote clean branch itself is synchronized.
The requested report is present only as an untracked local file and was not
pushed in this read-only audit.

## Conclusion

The remote `chore/phase4-clean-sync` branch contains the required core
application and the reviewed Phase 3, 3.1, 4, and 4.1 work. Both synchronization
commits are verified remotely, the default C3D and detector assets are
available, and all executed automated tests passed apart from the documented
symlink skip. No required source file is known to be missing, and no dataset
change was added by the clean-branch commits.

The repository is suitable to continue core Flask/C3D development from
`chore/phase4-clean-sync`, but it is not fully issue-free: the legacy
Streamlit camera flow is incompatible with current Flask config/auth, the
architecture documentation is stale, optional model assets are not on
GitHub, and `main` remains dirty/diverged. Do not describe the entire local
repository as 100% synchronized.
