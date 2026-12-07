# Phase 5.1 — Dataset Integrity, Provenance & Label Readiness

## Executive decision

**NOT READY for event-classifier training.** The local data tree is an
incomplete collection of Git LFS pointers and frame paths, not a verified
video-level training corpus. Source attribution, annotation meaning, source
video IDs, split assignments, and applicable dataset rights remain unresolved.
No statistical minimum sample size is asserted by this audit.

The mechanical gate is deliberately conservative. With no human-reviewed
configuration, an audit reports `BLOCKED_BY_LICENSE` first and includes the
other observed blockers. This is not a legal conclusion; it means no approved
license evidence was supplied to the tool.

## Scope and evidence boundary

- The clean synchronization worktree `chore/phase4-clean-sync` is the audit
  target. The separate `main` worktree and its pre-existing local changes were
  not modified.
- Dataset counts and baseline duplicate observations below are drawn from the
  preceding Phase 5 inventory in
  [the Phase 5 readiness report](phase5_dataset_readiness_report.md). They are
  not claims that this new utility has re-audited every media payload.
- The new utility only reads the selected local root and local Git LFS object
  store. It does not fetch LFS objects, download datasets, or change source
  files. Hydrated files are hashed; for available LFS image/video objects it
  verifies the cached payload SHA-256 against the pointer OID, once per unique
  OID, and checks the declared size.
- Image headers are inspected with Pillow. Videos are opened only to query
  container metadata through OpenCV; no video frame loop is performed.
- External dataset sources and license claims below are restricted to source
  references and findings already recorded in the Phase 5 report. No owners
  were contacted and no new web or dataset requests were made for this phase.

## Local inventory

The tracked `dataset/` tree contained **225,952 paths** in the prior inventory:

| Location | Paths | Previously observed content |
|---|---:|---|
| `dataset/train/` | 163,196 | 163,195 PNG LFS pointers and the two-byte `t` file |
| `dataset/test/` | 16,770 | 16,769 PNG LFS pointers and one malformed/incomplete pointer path |
| `dataset/Test/` | 45,970 | PNG pointers across nine event/normal folders |
| `dataset/test videos/` | 16 | MP4 LFS pointers (`T001`–`T015`, `T2-ano`) |
| **Total** | **225,952** | **225,934 PNG pointers, 16 MP4 pointers, and two extensionless entries** |

The checkout paths are LFS pointer text rather than hydrated images/videos.
The prior audit found all 16 sample-video payloads in the local LFS cache and
metadata-readable. One first-frame payload from each of 21 class folders was
also cached and decoded at 64×64; full image-cache coverage and the complete
resolution distribution were not established. The frame tree has no source
manifest, verified video IDs, or annotation files. The 16 sample videos have
no label mapping and therefore are not evidence of labeled training data.

The folders resemble an incomplete UCF-Crime-derived frame extraction, but
the repository does not establish source/version. The prior audit inferred
**541 frame-series candidates** by removing the trailing `_x264_<frame>`
suffix; these are filename-derived candidates, not verified source-video
IDs. The frame roots are case-fragmented (`train/`, `test/`, and `Test/`),
and normal examples occur only under `Test/NormalVideos/`.

Two extensionless entries were already identified as anomalous:

- `dataset/test/Abuse/ab`: LFS pointer declares a three-byte payload.
- `dataset/train/t`: contains `1\n` and is a pre-existing Git status/LFS
  artifact. It was preserved; this task did not alter it.

No videos were copied into the repository. Metadata distributions for all
local videos were not newly recomputed in this phase.

## Exact duplicates and leakage

### Confirmed by content identifier

The Phase 5 pointer-OID comparison found:

- 666 repeated frame-path occurrences for duplicate image payload identifiers.
- Four exact payload hashes appearing across split roots.
- Five exact payload hashes appearing under different class folders.
- Root `input_video.mp4` is an exact payload duplicate of
  `dataset/test videos/T008.mp4`; it is not an independent source recording.

These are **confirmed identical content identifiers**, not proof that the
source recordings are independent. If the same frame appears under multiple
labels, the directory labels need human resolution. If a payload repeats
across train/test roots, it must not be allowed to leak across evaluation
splits.

### Suspected source-video overlap

Filename grouping can flag likely frame sequences, but without an original
source manifest, camera/recording IDs, or a verified naming convention, those
groups remain **suspected**, not confirmed. The utility reports filename
derived overlaps as `filename_suspected` and keeps the verified
`source_video_id` field null until a human-reviewed configuration supplies
evidence. It does not use a random frame split.

The current audit does not perform near-duplicate/perceptual video matching.
That remains a separate future review item; exact SHA-256/OID checks cannot
identify resized, recompressed, cropped, or temporally overlapping videos.

## Annotation and label readiness

- Directory names such as `Fighting`, `Robbery`, or `NormalVideos` are stored
  as `existing_directory_label` candidates only.
- No local annotation sidecars or manifest verify what the folders mean,
  whether labels apply per frame or per full recording, or how ambiguous and
  co-occurring events are handled.
- The small sample MP4 set has no annotation mapping.
- Frame filenames provide frame-series candidates only. They do not prove
  source-video identity or temporal event boundaries.
- Source-native categories must remain separate until source and annotation
  definitions are verified. ATM pose/activity labels are not interchangeable
  with crime/event labels; original XD-Violence is multi-label; its
  single-label mirror is a separate derivative.
- Do not infer labels such as intrusion, intent, or guilt from folder names.

The audit tool can associate same-stem sibling annotation candidates. It does
not parse annotation semantics or promote any folder name to ground truth.
Human evidence is required to set reviewed label/annotation status.

## Licensing and provenance review

“Independently verified” below means verified against the dataset owner or
authoritative source, not merely copied from a Kaggle metadata field. The
prior Phase 5 report did not establish legal approval for training.

| Dataset | Official/source URL already recorded | License statement found | Independently verified? | Underlying video rights | Attribution / commercial / redistribution | Decision |
|---|---|---|---|---|---|---|
| Local UCF-Crime-like frame tree | [UCF-Crime project page](https://www.crcv.ucf.edu/projects/real-world/) | No applicable license found in repository or the cited project page | No; exact origin/version is unverified | Unclear | Project requests research citation; commercial use, redistribution, and model-derivative terms are not established | `unverified` — **NEEDS LEGAL REVIEW** |
| ATM Positions | [Kaggle ATM Positions page](https://www.kaggle.com/datasets/ashlinfurtado/atm-positions) | Page metadata says MIT while the description says CC BY 4.0 | No; conflicting declarations and underlying source rights unresolved | Unclear | Both declarations have attribution obligations; applicability, commercial permission, and redistribution of all components are unresolved | `unverified` — **NEEDS LEGAL REVIEW** |
| Ano-AAD | [Kaggle Ano-AAD page](https://www.kaggle.com/datasets/sayantanroy10121999/anomalous-action-detection-dataset) | Page declares CC BY-NC-SA 4.0 | No; underlying social/web video rights are not independently established | Unclear | Noncommercial restriction applies to covered material; attribution/share-alike obligations and treatment of model weights require legal review | `restricted` — **NEEDS LEGAL REVIEW** |
| XD-Violence, original | [Official XD-Violence project page](https://roc-ng.github.io/XD-Violence/) | No explicit license located in the recorded source review | No | Unclear | Citation is requested; no commercial or redistribution grant established | `unverified` — **NEEDS LEGAL REVIEW** |
| XD-Violence Single-Label Edition | [Kaggle mirror page](https://www.kaggle.com/datasets/bypktt/xd-violence) | Kaggle card says `Unknown` | No | Unclear | Original research citation is referenced; redistribution and derivative-model terms are unknown | `unverified` — **NEEDS LEGAL REVIEW** |

The source/rights references and the CC BY-NC-SA 4.0 declaration are documented
in [the prior Phase 5 report](phase5_dataset_readiness_report.md). Kaggle
categories and uploader descriptions are not legal proof of rights in
underlying recordings. No dataset with unresolved rights should be used for
training. `Ano-AAD` is marked `restricted` as a statement of the declared
noncommercial terms, not as permission for this project to use it.

## Readiness gate

The tool returns exactly one of:

- `READY_FOR_REVIEW`
- `NOT_READY`
- `BLOCKED_BY_LICENSE`
- `BLOCKED_BY_LABELS`
- `BLOCKED_BY_SPLIT_LEAKAGE`

The gate checks that media exists, source/license/labels/annotations/splits
have human evidence, local LFS payloads are available and valid, exact
cross-split or cross-label duplicates are reviewed, and each verified label
has at least one independent source group in train, validation, and test.
This last condition is only the mathematical minimum for nonempty partitions,
not evidence of statistically adequate evaluation. No sample-size threshold
is invented. Even `READY_FOR_REVIEW` is not an instruction to train.

With no review configuration, provenance and licenses remain `unknown` or
`unverified`, directory names stay candidate labels, and splits/source IDs
remain candidates. The data therefore remains **NOT READY**. Use
`BLOCKED_BY_LICENSE` as the first mechanical blocker when no approved license
evidence has been supplied; the report also lists label, split, source, and
duplicate blockers.

## Human follow-up required

1. Establish the exact provenance/version for the local frame collection and
   recover its authoritative source-video/split manifest.
2. Resolve dataset and underlying-footage rights for every intended use,
   including pretrained weights and any derivative/redistribution plans.
3. Determine whether each label is video-, segment-, or frame-level; provide
   annotation evidence without inventing timestamps or labels.
4. Review every confirmed duplicate group, all cross-split candidates, and
   all cross-class duplicates. Resolve suspected filename groups against
   original recording IDs.
5. Decide scientifically adequate per-class source-video sample sizes with
   human review; the tool intentionally does not choose this threshold.
6. Only after these steps, prepare a source-group-isolated train/validation/
   test manifest and seek separate approval before any download or training.

See [the manifest and run specification](phase5_1_dataset_manifest_spec.md)
for PowerShell usage and interpretation of the generated JSON files.

## Validation and state preservation

- The new synthetic-fixture tests are included in the complete Python run:
  **159 passed, 1 skipped**. This includes LFS parsing/missing objects,
  cached-object hash verification, exact/cross-split/cross-class duplicates,
  unknown labels/licenses, missing annotations, malformed media, empty data,
  gate outcomes, output safety, and source-file immutability.
- Existing JavaScript tests: **2 passed**.
- Python source compilation, `git diff --check`, new-file trailing-whitespace
  checks, and relative Markdown-link checks passed.
- This validation did **not** run the new utility over all 225,952 paths.
  Inventory and duplicate findings above are explicitly the prior Phase 5
  baseline; the new utility was exercised with small temporary synthetic
  fixtures. A complete local scan can be run later to an external output
  directory using the instructions in the manifest specification.
- Final branch status retained the pre-existing `M dataset/train/t` and
  previously untracked reports. The only Phase 5.1 files added are the audit
  utility, its synthetic tests, and these two documentation reports. No
  dataset/model files, detector/inference sources, secrets, or configuration
  were changed by this task. No package was installed, no dataset/LFS object
  was downloaded, and nothing was committed or pushed.