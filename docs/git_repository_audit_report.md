# Git Repository Audit Report

## Audit outcome

**Commit and push were not performed.** The current local `main` and `origin/main` have diverged, tracked dataset content is present, and the worktree contains tracked deletions and an ambiguous large untracked inventory file. No files were staged, no tracked files were removed from the index, and no existing worktree changes were discarded.

## Repository and branch

- Repository remote: `https://github.com/shivakumar081220/Anomoly.git`
- Current branch: `main`
- Local HEAD at audit: `b13efa140c`
- Fetched upstream HEAD: `0168327600`
- Ahead/behind after `git fetch origin`: **4 local-only commits, 28 upstream-only commits**
- No merge, rebase, cherry-pick, or revert operation was in progress.
- Local-only commits include model/application commits and two merge commits. Upstream-only commits include dataset additions. The histories must be reconciled without force-pushing before a push can be considered.
- A non-mutating merge preview returned a merge-tree object without reporting conflicts, but the merge was not executed.
- The local and upstream dataset trees differ by **196,332 paths** (44,556 additions, 122,959 detected renames, and 28,817 deletions from the comparison direction `origin/main` to local `HEAD`). The local-only history includes a dataset/LFS commit. Because dataset tracking is being left unchanged and dataset files must not be pushed, this branch cannot be pushed as-is. No dataset paths were staged.

## Worktree inventory

| State | Count | Notes |
|---|---:|---|
| Modified tracked files | 28,228 | Includes 28,188 modified tracked files under `dataset/`. |
| New untracked files | 37 | Includes source, tests, documentation, `.env.example`, and the unclear `project_structure.txt`. |
| Deleted tracked files | 6 | Four source/test paths and two tracked Python bytecode files. |
| Staged files | 0 | The index was empty before this audit; no files were staged. |

The inventory counts above were captured before this requested report was created. The report itself adds one untracked file, so the current untracked count is 38.

The four deleted tracked source/test paths are `backend/services/preprocessing_service.py`, `backend/utils/video_utils.py`, `start.py`, and `tests/test_start.py`. The two other deletions are tracked Python cache bytecode. These deletions were left untouched pending explicit review/approval.

There are 43 tracked non-dataset paths in the source diff summary (including deletions). The non-dataset changes cover application/backend code, tests, documentation, configuration, and utilities. The 37 untracked files were inventoried but not staged; all candidates require the usual final content review before a later commit.

## Dataset and generated-data findings

- The repository contains a `dataset/` directory, including `Test`, `Train`, and `test videos` subdirectories.
- `git ls-files 'dataset/**'` reports **241,691 already-tracked dataset paths**. **28,188** of those tracked dataset paths currently appear modified.
- Dataset paths are also present in Git LFS listings and in the fetched/local commit histories.
- `.gitignore` already contains `dataset/`, but ignore rules do not untrack files already in Git.
- No dataset paths were staged or committed by this audit. Removing dataset paths from tracking would be a separate, large index/history change and was not attempted; approval is required before changing tracking.

The existing ignore file covers virtual environments, Python bytecode, `.env` files (while allowing `.env.example`), common storage upload/processed/temp/clip/live/explanation directories, SQLite files at the storage root, and the dataset directory. `.env` is absent. The untracked `.env.example` contains blank secret/credential values and is a safe template.

Additional ignore coverage still merits review: `.pytest_cache` currently has an internal ignore file; `log.log` is already tracked; and there are no explicit root rules for logs or all per-user storage/database subdirectories. Adding ignore rules alone would not untrack `log.log` or any other existing tracked path. No ignore changes were made during this audit.

## Large files

- `c3d.pickle`: **244,863,781 bytes (233.52 MiB)** in the working tree; already tracked through Git LFS (245 MB in the LFS listing), with a 134-byte pointer in Git. It is also present in the fetched upstream tree. It was not staged or changed.
- `exps/models/epoch_*.pt`: seven existing tracked checkpoint paths, each approximately 8.07 MiB in the working tree. They were not changed or staged.
- `project_structure.txt`: **35,700,133 bytes (about 34.05 MiB)**, untracked, and begins with a generated Windows folder-path listing. Its purpose and whether it is an intended deliverable are unclear; it was not staged.
- A scan outside dataset, virtual-environment, and cache directories found no other working-tree files over 50 MiB. This does not imply the dataset history has been removed; dataset content is already tracked and requires a separate approved decision.

No new large model asset was added in this audit. Git LFS was not configured or invoked to add anything.

## Staging, commit, and push

- Selective staging: **not performed**.
- Staged-name review and staged diff checks: no staged diff existed.
- Commit: **not created**; commit hash/message: not applicable.
- Push: **not attempted**.
- `git fetch origin` succeeded and advanced `origin/main` from `f3c83c4860` to `0168327600`.
- Push is blocked by the **4-ahead/28-behind divergence**. No merge, rebase, or force-push was attempted.

## Approval and follow-up blockers

Before attempting to synchronize or push:

1. Reconcile the local branch with the 28 newer `origin/main` commits using an agreed non-force-push workflow. The audit stopped rather than merging or rewriting history.
2. Decide whether the 241,691 tracked dataset paths should remain tracked or be removed from tracking in a future commit. No dataset tracking/history change has been made.
3. Decide whether the four tracked source/test deletions are intended for a future commit. They remain present in the worktree as deletions.
4. Decide whether the 34 MiB generated-looking `project_structure.txt` is an intended project file. It remains untracked.
5. Review the tracked `log.log` and any future ignore/index changes for runtime-data cleanup; no tracked log was removed.

The user approved a normal merge, approved including the four source/test deletions in a future commit, chose to keep dataset tracking unchanged, chose to exclude `project_structure.txt`, and chose to leave `log.log` tracked. The normal merge was still not executed: a merge followed by pushing this branch would include the local-only dataset history/tree differences, contrary to the no-dataset-push requirement. The safe-push operation remains blocked.

Before creating any commit or pushing, decide whether to keep the current branch unpushed until its dataset-bearing local history is resolved, or to prepare a separate branch from the fetched upstream that contains only reviewed non-dataset project changes. Repeat the full staged-file, secret, dataset, size, and remote checks on any proposed push branch.
