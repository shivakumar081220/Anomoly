# Phase 4.2 — Clean Git Synchronization Report

## Result

- Original branch: `main`, HEAD `b13efa140caff695583eb944aeacc8528e62d95f`.
- Starting point: `origin/main` at `0168327600a614092cb83ad205739fbeb5e04ef7`.
- New branch: `chore/phase4-clean-sync`, created from that exact upstream commit.
- Primary synchronization commit: `cc915db2c5165c30cef68258c796ee9672fc2785`
  (`chore: sync completed phases 3 and 4`).
- Push: succeeded to `origin/chore/phase4-clean-sync`; upstream tracking was
  configured. The remote branch matched the local commit after the push.
- The original `main` branch and its existing worktree were not checked out,
  reset, stashed, or edited. Its HEAD remained unchanged.

## Local commits reviewed

The four commits in `origin/main..main` were inspected individually and were
not cherry-picked:

| Commit | Subject | Handling |
|---|---|---|
| `b13efa140caff695583eb944aeacc8528e62d95f` | Merge remote-tracking branch `origin/main` | Excluded; contains mixed local history and dataset differences. |
| `0858efe67ee35a6190aa6f5bc6e21e3da22a71a7` | Merge remote-tracking branch `origin/main` | Excluded; contains mixed local history and dataset differences. |
| `42ce18b92d07471c6ef3137eb7511b30db592912` | Add anomaly monitoring and unified startup | No commit cherry-picked; reviewed non-dataset application work was transferred selectively. |
| `49d475b082570bec15a3f83c7ca026d5166280cd` | Add dataset and C3D model via Git LFS | Excluded entirely; dataset/LFS history was not transferred. |

## Changes transferred

The primary commit contains 74 reviewed paths (11,491 insertions and 588
deletions): 37 additions and 37 modifications. They comprise:

- Flask authentication, sessions, CSRF, rate limiting, SQLite ownership and
  access controls: `backend/app.py`, `backend/config.py`,
  `backend/database.py`, `backend/routes/auth_routes.py`,
  `backend/services/auth_service.py`, `backend/utils/auth.py`, account/login/
  registration templates, and authentication tests.
- Camera allowlisting and SSRF protections, live monitoring, video ownership,
  temporal localization, explainability, evidence retrieval, and incident
  reports: the related `backend/routes/`, `backend/services/`, and
  `backend/utils/` modules, with their tests and phase reports.
- Flask templates, CSS, JavaScript, and result-timeline helpers; `run.py`;
  updated README, architecture documentation, requirements, `.gitignore`, and
  the safe `.env.example`.
- Optional object/activity/event-classification and training utilities with
  their tests and optional dataset-tool dependency declaration.
- Small shared utility cleanups. The C3D model definition and anomaly scoring
  logic were not changed; `backend/inference.py` retains the 0.030/0.050
  threshold bounds and existing classification calculations.

The legacy Streamlit `app.py` and its `requests`/`streamlit` requirements were
kept from upstream rather than replaced by the local Flask-only entry point.
The Flask application is launched with `python run.py`. The legacy Streamlit
workflow against the new authenticated APIs was not revalidated.

## Dataset, deletions, and large files

- No dataset paths, dataset changes, or dataset history appear in the primary
  commit. The branch is based on `origin/main`, so its pre-existing tracked
  dataset remains part of the upstream baseline; it was not removed or altered
  by this commit.
- The six local-worktree deletions were not transferred:
  `backend/__pycache__/inference.cpython-312.pyc`,
  `backend/__pycache__/inference.cpython-39.pyc`,
  `backend/services/preprocessing_service.py`,
  `backend/utils/video_utils.py`, `start.py`, and `tests/test_start.py`.
  The source/test versions from `origin/main` remain present.
- `c3d.pickle` remains the upstream Git LFS asset (244,863,781 bytes). Its
  pointer is unchanged; the existing LFS object was materialized only in the
  isolated worktree for testing and its SHA-256 matched the existing local
  model. `exps/models/epoch_80000.pt` (8,460,133 bytes) also has the same
  upstream object. No model checkpoint or `.gitattributes` change was
  committed.
- `project_structure.txt` (35,700,133 bytes) was excluded as a generated
  structure dump. No selected new file exceeded 50 MiB.

One checkout limitation remains: Git LFS reported that
`dataset/train/t` should have been an LFS pointer but was not. The upstream
blob and worktree file are both two bytes, but the isolated worktree reports
that path as modified. It was never staged, committed, or pushed, and was left
untouched. This does not appear in the branch's committed diff.

## Configuration and sensitive-data review

- `.env` and local credentials were not transferred. `.env.example` contains
  blank secret values; its machine-specific cache path was removed.
- A scan of transferred text files found no common private-key, API-token, or
  populated-secret patterns. This was a targeted pattern scan, not a complete
  security audit.
- `.gitignore` retains existing rules and covers virtual environments, Python
  and test caches, local databases, logs, user storage, evidence, and dataset
  directories. Existing tracked dataset paths remain tracked in the upstream
  baseline.

## Validation

Environment: Windows, Python 3.10.9.

- Python tests: `python -m pytest -q` — **142 passed, 1 skipped**.
  The first run had one failure because the isolated worktree initially held
  the C3D LFS pointer instead of its existing model object. After
  `git lfs checkout c3d.pickle` materialized the matching object, the complete
  suite passed.
- JavaScript helper tests: `node --test tests/test_result_helpers.js` —
  **2 passed**.
- Python compilation: `python -m compileall -q backend training` — passed.
- Whitespace validation: `git diff --cached --check` and the committed
  `git diff --check origin/main...HEAD` — passed.
- Commit review confirmed no dataset paths, model assets, `.gitattributes`,
  `app.py`, or deleted source files in the changeset. No browser or new live
  video inference test was run for this Git synchronization task; see the
  retained Phase 4.1 report for its earlier test record.

## Remaining review items

- The original `main` worktree remains dirty as it was before this task,
  including its pre-existing dataset modifications and six deletions.
- The isolated worktree has the LFS checkout discrepancy for
  `dataset/train/t` described above. No dataset file was included in the
  pushed changes.
- `project_structure.txt` remains only in the original worktree and was not
  transferred. No source deletion, model replacement, or unresolved large
  project asset was included in the new branch.
