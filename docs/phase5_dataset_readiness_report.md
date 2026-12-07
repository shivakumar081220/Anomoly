# Phase 5 — Dataset Readiness, Quality & Training Feasibility Audit

| Audit field | Value |
|---|---|
| Date | 2026-12-06 |
| Repository | `shivakumar081220/Anomoly` |
| Branch inspected | `chore/phase4-clean-sync` |
| HEAD | `35c9b92e67a3e16173e84330ab9a15d5b1e6a42d` |

## Executive decision

**NOT READY — do not train an event classifier from the currently available
local data.** The checked-out `dataset/` tree contains Git LFS pointer text.
All 16 small sample-video payloads are cached in `.git/lfs/objects` and can be
metadata-read, but they have no label manifest and are not a training set. The
external Kaggle cache is absent; representative frame payloads are cached, but
full frame-cache coverage was not enumerated. The frame tree has cross-split
and cross-label exact-content duplicates. Candidate external datasets are not
locally present and have unresolved or restrictive rights.

No model was trained, no dataset was downloaded, and no data, model, or
application code was changed. The only files created for this phase are this
report and [the training plan](phase5_event_classifier_training_plan.md).

## Scope and method

- Inspected the clean synchronization worktree only. The original `main`
  worktree was not visited or changed.
- Read the tracked `dataset/` Git tree, file names, Git LFS pointer metadata,
  path-level class structure, repository dataset tooling and README inventory.
- Compared SHA-256 identifiers embedded in the tracked LFS pointers. This
  identifies exact duplicate payloads without retrieving or decoding media.
- Checked the default external cache
  (`%USERPROFILE%\.cache\anomoly\datasets`) and `ANOMOLOY_DATA_CACHE`; neither
  was present/set. No Kaggle API request, dataset download, or LFS fetch was
  made.
- Checked official/publisher dataset pages and license pages linked below.
  Kaggle file-list counts recorded in the repository README are historical
  metadata and were not refreshed from the Kaggle API during this audit.
- Checked Python/PyTorch and visible GPU state without installing packages.

## Local dataset inventory

### `dataset/` in this checkout

The Git tree has 225,952 tracked paths under `dataset/`:

| Root | Entries | Content found |
|---|---:|---|
| `dataset/train/` | 163,196 | 163,195 PNG pointers plus `t`, a two-byte text file. |
| `dataset/test/` | 16,770 | 16,769 PNG pointers plus `Abuse/ab`, a pointer to a three-byte payload. |
| `dataset/Test/` | 45,970 | PNG pointers in nine event/normal folders. |
| `dataset/test videos/` | 16 | MP4 LFS pointers named `T001`–`T015` and `T2-ano`; all 16 target objects are cached locally and metadata-readable, but the checkout paths remain pointers. |
| **Total** | **225,952** | **225,934 PNG pointers, 16 MP4 pointers, and 2 extensionless entries.** |

All 225,934 PNG Git blobs are only 128–130 bytes, and the 16 MP4 blobs are
131–132 bytes. They contain Git LFS pointer records, not media at the checkout
paths. All 16 MP4 payloads were found in the local LFS object store and opened
with OpenCV for header metadata only; no video frame loop was run. One first
PNG frame from each of the 21 class folders was also found in the LFS cache
and decoded for dimensions; all 21 sampled images were 64×64. Full image-cache
coverage and the complete image-resolution distribution were not measured.

The 16 local sample videos have no label mapping, annotation, or source-record
manifest. Their metadata is:

| File | Resolution | FPS | Frames | Duration (s) |
|---|---:|---:|---:|---:|
| `T001.mp4` | 636×360 | 25 | 264 | 10.560 |
| `T002.mp4` | 320×240 | 30 | 298 | 9.933 |
| `T003.mp4` | 1280×720 | 23.97 | 584 | 24.364 |
| `T004.mp4` | 360×640 | 30 | 171 | 5.700 |
| `T005.mp4` | 320×240 | 10 | 151 | 15.100 |
| `T006.mp4` | 256×256 | 25 | 923 | 36.920 |
| `T007.mp4` | 320×240 | 10 | 61 | 6.100 |
| `T008.mp4` | 320×240 | 30 | 195 | 6.500 |
| `T009.mp4` | 1920×1080 | 15.416 | 103 | 6.681 |
| `T010.mp4` | 256×256 | 25 | 1,283 | 51.320 |
| `T011.mp4` | 320×240 | 10 | 111 | 11.100 |
| `T012.mp4` | 320×240 | 30 | 582 | 19.400 |
| `T013.mp4` | 320×240 | 30 | 361 | 12.033 |
| `T014.mp4` | 320×240 | 30 | 2,878 | 95.933 |
| `T015.mp4` | 320×240 | 30 | 321 | 10.700 |
| `T2-ano.mp4` | 320×240 | 10 | 241 | 24.100 |

Across these 16 videos, resolution counts are 320×240: 10; 256×256: 2; and
one each at 636×360, 1280×720, 360×640, and 1920×1080. FPS is 10: 4; 25: 3;
30: 7; and one each at approximately 23.97 and 15.416. Durations range from
5.700 to 95.933 seconds (median 11.567, mean 21.653). These small,
unlabelled sample videos do not establish the distribution of any full source
dataset.

- `input_video.mp4` at the repository root is 320×240, 30 FPS, 195 frames,
  6.5 seconds, and has no verified ground-truth label. Its SHA-256 exactly
  matches the LFS payload hash for `dataset/test videos/T008.mp4`; it is the
  same video, not another independent source.
- The `anomaly_result_final.mp4` file is a generated result, not an independent
  labeled source video.
- `storage/` contains only three `.gitkeep` entries and one 81,920-byte SQLite
  database; no additional local videos were found there.
- The two extensionless entries are malformed/incomplete: `dataset/test/Abuse/ab`
  points to 3 bytes; `dataset/train/t` contains `1\n` and is not an LFS pointer.
  `dataset/train/t` also appears modified in `git status` because of the
  existing LFS filter/status discrepancy; its raw content was not edited.
- The LFS object hashes show 16 distinct payload hashes among the 16 MP4
  pointers. The objects are locally cached; no remote LFS availability check
  or fetch was made.

The folders resemble an incomplete **UCF-Crime-derived frame extraction**:
their event names and frame naming pattern (`<video>_x264_<frame-index>.png`)
match categories described by the [UCF-Crime project page](https://www.crcv.ucf.edu/projects/real-world/).
However, no source URL, dataset README, version, original video split manifest,
license, or attribution file is present in this repository. Treat this
identification as a strong structural hypothesis, not verified provenance.
The official page describes UCF-Crime as 1,900 long videos, 13 anomaly classes
plus normal activity, and video-level training labels; this checkout contains
only 541 filename-inferred frame-series groups and no hydrated source videos.

### Frame counts and filename-inferred source groups

Group counts below are inferred by stripping the trailing frame-number suffix
from PNG filenames. They are **not verified original-video IDs**. The
case-distinct roots `Test/` and `test/` are reported separately because there
is no split manifest explaining their relationship.

| Root / folder label | PNG frames | Inferred source groups |
|---|---:|---:|
| `train/Abuse` | 19,076 | 48 |
| `train/Arrest` | 26,397 | 45 |
| `train/Arson` | 24,421 | 41 |
| `train/Assault` | 10,360 | 47 |
| `train/Burglary` | 39,504 | 87 |
| `train/Explosion` | 18,753 | 29 |
| `train/Fighting` | 24,684 | 45 |
| `test/Abuse` | 297 | 2 |
| `test/Arrest` | 3,365 | 5 |
| `test/Arson` | 2,793 | 9 |
| `test/Assault` | 2,657 | 3 |
| `test/Burglary` | 7,657 | 13 |
| `Test/Explosion` | 6,510 | 21 |
| `Test/Fighting` | 1,231 | 5 |
| `Test/NormalVideos` | 16,383 | 59 |
| `Test/RoadAccidents` | 2,663 | 23 |
| `Test/Robbery` | 835 | 5 |
| `Test/Shooting` | 7,630 | 23 |
| `Test/Shoplifting` | 7,623 | 21 |
| `Test/Stealing` | 1,984 | 5 |
| `Test/Vandalism` | 1,111 | 5 |
| **Total PNG frame paths** | **225,934** | **541 inferred groups** |

These are counts of pointer paths, not usable training examples. `train/` has
no normal folder and only seven event folders. The two test roots split the
remaining labels and have very small inferred test groups for some categories.
Normal examples occur only under `Test/NormalVideos/`. The incomplete and
case-fragmented layout prevents a trustworthy train/validation/test protocol.

### Other named dataset candidates

The following are known only as remote Kaggle dataset candidates described in
the tracked README/tool configuration. **None is present in the checkout or
the default external cache.** Kaggle counts below are from the repository's
recorded v1/v2 metadata inventory, not from local media inspection; they
should be refreshed only as a separate, approved metadata-only operation.

| Dataset | Expected local/cache path | Local status | Recorded remote inventory and labels | Annotation / metadata limits |
|---|---|---|---|---|
| ATM Positions | External cache `selected/atm_positions/...`; no project `dataset/ATM` directory | **Absent** | v1 inventory: 17,909 files (17,894 JPG, 11 MP4, 2 PNG, 1 CSV, 1 PY). Folder-count candidates: Exiting 3,529; Looking_back_left 3,607; Looking_back_right 3,326; Normal 3,548; Suspicious 3,884. | The JPGs/CSV are pose-oriented assets, not a local video annotation set. The CSV has 17,056 rows of 133 values (class plus 33 pose landmarks) but no source-video ID or timestamp in the recorded sample inspection. The 11 listed MP4s have not been obtained or inspected. |
| Ano-AAD | External cache `selected/anomalous_action/...`; no project directory | **Absent** | v1 inventory: 395 MP4s. Folder labels: Arrest 49, Attack 38, Burglary 48, Explosion 49, Fighting 50, Ill-treatment 32, Normal Videos 41, Traffic Irregularities 13, fire-raising 49, violence 26. | Repository inventory lists no temporal/box sidecars. The Kaggle description calls these video-level action categories; no local timestamps, frame labels, durations, resolutions, or FPS are available. |
| XD-Violence Single-Label Edition | External cache `selected/xd_violence/...`; no project directory | **Absent** | v2 inventory: 4,464 MP4s; folders Abuse 38, CarAccident 468, Explosion 358, Fighting 484, Normal 2,349, Riot 473, Shooting 294; recorded split counts train 3,711/test 753. | Kaggle card says 4,463 videos while its listed inventory says 4,464. The mirror describes single-label filtering of the original multi-label data; the checked inventory lists no annotation sidecars. No videos or metadata were inspected locally. |

No other media dataset was established in the project configuration. The
category-folder frame tree is the only local dataset-like content. The ATM,
Ano-AAD, and XD-Violence folders in the training code are source identifiers
for explicitly selected external cache items; they do not prove that the data
is downloaded.

## Annotation and taxonomy assessment

### What the local tree actually labels

- The local frame folders supply **folder-level category names** only.
  They do not provide verified frame-level labels, event start/end times,
  original frame rates, or temporal alignment.
- No local CSV, TXT, JSON, XML, YAML, or other annotation sidecar was found
  under `dataset/`. There is no local video-to-label manifest.
- Normal frames exist only in the `Test/NormalVideos/` folder; there is no
  normal training group in the current `train/` tree.
- Because the source and split manifests are absent, it is not safe to claim
  that a frame inherits a temporally accurate event label, or that each
  folder's filename prefixes identify the original source recording.

### External label sources are not interchangeable

| Source | Published/recorded label structure | Consequence |
|---|---|---|
| Suspected UCF-Crime frame tree | 13 anomaly categories plus normal; local folders are incomplete and only video/frame-level category candidates. | Keep original category labels separate; no event timestamps are available in this checkout. |
| ATM Positions | Exiting, Looking_back_left, Looking_back_right, Suspicious, Normal; pose/image-focused. | These are behavior/pose labels, not equivalent to crime/event labels. Do not merge `Suspicious` into a crime class. |
| Ano-AAD | Nine video-level abnormal categories plus normal. | No temporal boundaries were found in the recorded Kaggle file inventory. |
| Original XD-Violence | Six violence types with co-occurring labels plus normal/non-violent clips; official project page links test annotations with frame-index start/end pairs. | This is a multi-label source; do not silently convert co-occurring labels to one class. The Kaggle Single-Label Edition is a separate filtered derivative. |

The local candidate taxonomy can include source-native names such as Fighting,
Stealing, Robbery, RoadAccidents, Arson, Burglary, Vandalism, and Normal, but
only after source/version and annotation provenance are confirmed. ATM has no
robbery/stealing taxonomy; the cited Ano-AAD and XD-Violence source categories
also differ. `Intrusion`, `Fire`, and `Accident` are not universally defined
cross-dataset labels. Preserve source-specific namespaces until an expert
label-crosswalk is reviewed. Do not create labels from filenames or missing
intervals.

## Duplicate and leakage assessment

The SHA-256 values embedded in all 225,950 PNG/MP4 LFS pointers were compared
without downloading their target media:

- PNG paths: 225,934; unique underlying payload hashes: 225,268; **666
  duplicate frame-path occurrences**.
- MP4 pointer paths: 16; unique payload hashes: 16.
- **Four exact frame hashes occur in more than one top-level split root**
  (`train`, `test`, or `Test`). One hash occurs in 81 paths spanning three
  roots; another occurs in 65 paths spanning three roots. These include repeated
  frame payloads with different class-folder names.
- **Five exact frame hashes occur under multiple class-folder labels.** One
  occurs in both `train/Arrest` and `train/Arson`; two others cross
  `Test/Shoplifting` into `train/Arrest` or `train/Arson`.
- Filename-derived source prefixes do not overlap between the three frame
  roots, but the roots have no authoritative split mapping or source IDs. This
  does not negate the exact frame-hash overlaps or prove source-video
  independence. Duplicate-looking frames may be blank/constant frames or
  actual shared content; they could not be visually inspected because payloads
  are absent.
- No perceptual comparison of hydrated frames or full source videos was
  possible. Near-duplicate clips, shared camera sequences, mirrored/transcoded
  videos, and cross-dataset overlaps remain unassessed.

**Leakage decision:** The local extracted-frame set is not safe for a random
frame split. Any future split must group by verified original source recording
and keep all its frames/clips in one partition. The observed exact-hash
cross-root and cross-label cases must be investigated before the frame set is
used at all. The 16 sample MP4s have distinct byte hashes, but no labels or
verified source-video relationships; `T008.mp4` duplicates the root sample.

## Licensing audit

The license statuses below distinguish a page's declared license from verified
rights in the underlying source videos. A Kaggle license field is not, by
itself, proof that an uploader owns or can sublicense every video in a
collection.

| Dataset/source | Official or publisher source and evidence | License / commercial permission | Attribution, redistribution, derivative model | Status |
|---|---|---|---|---|
| Local UCF-Crime-like frame tree | [UCF-Crime project page](https://www.crcv.ucf.edu/projects/real-world/) documents the matching 13 anomaly categories and points to dataset downloads/annotations. Repository contains no source citation or license file; exact origin/version is not verified. | No license or commercial permission established by the checked page. | Research citation is listed by the project; dataset redistribution and model-derivative terms are not established. | **NEEDS LEGAL REVIEW** |
| ATM Positions | [Kaggle ATM Positions page](https://www.kaggle.com/datasets/ashlinfurtado/atm-positions): page metadata declares MIT, while the description says “Attribution 4.0 International (CC BY 4.0).” This conflict was visible in the page metadata on audit date. | MIT and CC BY 4.0 generally permit commercial use subject to their terms, but the dataset's applicable license and underlying source-video permissions are ambiguous. | MIT requires retaining its notice; CC BY requires credit, license link, and change indication. Redistribution/derivative-model permission for every source component is unverified. | **NEEDS LEGAL REVIEW** |
| Ano-AAD | [Kaggle Ano-AAD page](https://www.kaggle.com/datasets/sayantanroy10121999/anomalous-action-detection-dataset) declares CC BY-NC-SA 4.0 and describes footage collected from social media/web sources. | The declared license excludes commercial use. Under the [CC BY-NC-SA 4.0 deed](https://creativecommons.org/licenses/by-nc-sa/4.0/), sharing/adaptation is allowed only with attribution, noncommercial use, and share-alike terms. Underlying video rights are not independently established by the page. | Attribution and share-alike apply to covered material. Whether trained weights count as an adaptation/derivative is not established by the dataset card and requires legal review. | **NEEDS LEGAL REVIEW** |
| XD-Violence, original | [Official XD-Violence project page](https://roc-ng.github.io/XD-Violence/) describes the 4,754-video, 217-hour, weakly labeled multi-label dataset and links original videos/test annotations. The checked page does not grant an explicit license. | No license or commercial permission established; do not infer permission from public download links. | The page asks users to cite the paper; citation is not a license. Redistribution and model-derivative rights remain unknown. | **NEEDS LEGAL REVIEW** |
| XD-Violence Single-Label Edition | [Kaggle mirror page](https://www.kaggle.com/datasets/bypktt/xd-violence) labels its license **Unknown**, states it removes multi-label videos, and directs users to the original source for unmodified data. | Permission, including commercial use, is unknown. | Attribution requested through the original research citation, but no redistribution or derivative-model license is established. | **NEEDS LEGAL REVIEW** |

CC BY 4.0's official [deed](https://creativecommons.org/licenses/by/4.0/)
allows commercial sharing/adaptation with attribution; that does not resolve
the ATM page's contradiction or clear rights to underlying footage. Legal
review is required before selecting any unresolved dataset for training,
deployment, or redistribution. Do not train on ATM, Ano-AAD, or XD-Violence
under this audit.

## Training feasibility and hardware

**Feasibility: NOT READY.**

1. The checkout paths are LFS pointers. Although the 16 small sample-video
   payloads are cached, they are unlabelled and lack source/split manifests;
   the external Kaggle cache and its manifest are absent. No labeled,
   training-ready video dataset is available locally.
2. The local frame tree lacks source/video manifests and annotation intervals,
   has incomplete class/split coverage, and contains exact duplicate frames
   across split roots and labels.
3. Rights/provenance for the local tree are unverified. External candidates
   require legal review; one explicitly prohibits commercial use, one is
   license-ambiguous, and XD-Violence's license is unknown.
4. The optional Kinetics MC3-18 initialization weights
   `models/activity/mc3_18_kinetics400.pth` and event checkpoint
   `models/event_classifier/event_classifier.pt` are absent in this worktree.
   The project's existing MC3 training entry point therefore cannot start
   from its documented pretrained weights without an explicitly approved
   acquisition of those weights.

**Hardware observed:** Windows 11; Python 3.10.9; NVIDIA GeForce GTX 1650 with
about 4 GB reported adapter memory; Intel Iris Xe also visible. The active
PyTorch is `2.10.0+cpu`, `torch.version.cuda` is `None`, and
`torch.cuda.is_available()` is `False`. The machine has a GPU, but this Python
environment cannot use it. No CUDA package was installed.

The project already proposes a small MC3 setup (batch size 1, 16 frames,
112-pixel crop, `layer4` fine-tuning, learning rate `1e-4`, 20 epochs with
early stopping). These are configuration defaults, not a validated recipe.
On 4 GB VRAM, retain a frozen backbone/head-first strategy and a tiny batch if
CUDA is later available; CPU can support data/shape smoke tests but practical
training time is unknown. No speed, memory, or accuracy claim is made.

### Current-worktree versus historical README claims

The README records earlier local testing with MC3/object weights and a
six-video external-cache preflight. Those claims describe an earlier
environment; they are not reproducible from this checkout: the optional MC3
weights and event checkpoint are absent, `ANOMOLOY_DATA_CACHE` is unset, and
the default external cache does not exist. The README also warns that
Torchvision pretrained weights may carry terms derived from training datasets.
Treat its earlier runs as historical evidence, not current local availability
or a licensing clearance.

## Validation and preservation

| Check | Result |
|---|---|
| `python -m pytest -q -p no:cacheprovider -rs` | **142 passed, 1 skipped**, 14 third-party deprecation warnings. Skip: directory symlinks unavailable on this Windows host. |
| `node --test tests/test_result_helpers.js` | **2 passed**. |
| `python -m compileall -q backend training` | Passed; bytecode output was directed outside the worktree. |
| Dataset/model/application changes | None made. No training, download, LFS fetch, package installation, or source-code change. |

## Project-worktree preservation

At the start of this phase, the isolated clean branch already showed
`M dataset/train/t` and the untracked Phase 4 audit report
`docs/final_repository_push_verification_report.md`. They predate Phase 5 and
were not edited. The only paths added by this phase are the two requested Phase
5 documentation files; the pre-existing LFS status artifact remains untouched.
Nothing was staged, committed, or pushed.

## Sources

- [Project README and recorded metadata inventory](../README.md)
- [UCF-Crime project page](https://www.crcv.ucf.edu/projects/real-world/)
- [ATM Positions Kaggle page](https://www.kaggle.com/datasets/ashlinfurtado/atm-positions)
- [Ano-AAD Kaggle page](https://www.kaggle.com/datasets/sayantanroy10121999/anomalous-action-detection-dataset)
- [CC BY-NC-SA 4.0 deed](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/)
- [XD-Violence official project page](https://roc-ng.github.io/XD-Violence/)
- [XD-Violence official label README](https://roc-ng.github.io/XD-Violence/images/ReadMe.md)
- [XD-Violence official test annotations](https://roc-ng.github.io/XD-Violence/images/annotations.txt)
- [XD-Violence Kaggle Single-Label Edition](https://www.kaggle.com/datasets/bypktt/xd-violence)
