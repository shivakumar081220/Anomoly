# Phase 5.2 — Full Dataset Integrity Audit

## 1. Executive summary

**Audit completed against the full local `dataset/` tree. Training decision:
NO-GO.** The mechanical readiness status is `BLOCKED_BY_LICENSE`; labels,
annotations, source provenance, split independence, cross-split duplicate
hashes, and missing local LFS payloads are additional blockers. The data
inventory is not evidence that these files are suitable training examples.

The audit was read-only with respect to the dataset. It did not download,
fetch, hydrate, move, rename, delete, or relabel data. It did not run training,
inference, GPU work, or model metrics. Generated audit output was first
written outside the repository and the two requested CSV deliverables were
then copied to `docs/`.

## 2. Date, environment, and repository state

- Audit date: **2026-12-06** (Windows local time).
- Environment: Windows; Python **3.10.9**.
- Branch: `chore/phase4-clean-sync`.
- HEAD: `35c9b92e67a3e16173e84330ab9a15d5b1e6a42d`.
- Dataset root: repository-relative `dataset/`; the audit did not scan the
  entire repository.
- Media inspection: Pillow image verification and OpenCV container metadata
  only. No video frame loop or GPU operation was used.
- The original `main` worktree was not used or modified.
- Pre-existing `M dataset/train/t` remains unchanged. Its SHA-256 before and
  after the audit is
  `4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865`.

## 3. Inventory scope and counts

The run completed over the full tree with no directory scan errors.

| Inventory measure | Result |
|---|---:|
| Total paths (files plus directories; root itself excluded) | 225,976 |
| Regular files | 225,952 |
| Directories | 24 |
| Symlink files/directories | 0 / 0 |
| Special filesystem entries | 0 |
| Empty directories | 0 |
| Extensions | 225,934 `.png`; 16 `.mp4`; 2 extensionless |
| Media files | 225,950 (225,934 images, 16 videos) |
| Annotation files found | 0 |
| Metadata/source-manifest files found inside `dataset/` | 0 |
| Scan errors | 0 |

The two extensionless entries differ:

- `test/Abuse/ab` is a valid LFS pointer for a 3-byte payload; the local
  object is present and its declared size matches. It is classified as
  `other`, not as image or video, because it has no media extension.
- `train/t` is a 2-byte non-LFS file. It was already modified before this
  phase and was not changed.

Recognized split path candidates are **163,195 train**, **62,739 test**, and
**16 unknown** (the 16 files under `test videos/`). There is no recognized
validation root. Upper/lowercase `Test/` and `test/` paths both normalize to
the `test` candidate. The `test videos/` directory is not automatically
treated as an evaluation split. These are path-derived candidates, not
verified split assignments.

## 4. LFS and local media availability

| LFS/media measure | Result |
|---|---:|
| Valid Git LFS pointers | 225,951 |
| Malformed pointer files | 0 |
| Locally available LFS targets | 197,134 |
| Missing or otherwise unavailable LFS targets | 28,817 |
| Actual media payloads accessible locally | 197,133 |
| Accessible media with readable metadata | 197,133 |
| Unreadable media or scan errors | 0 |

Of the locally available LFS targets, 197,133 are media payloads whose
SHA-256 was checked against the pointer OID; one is the extensionless,
non-media `test/Abuse/ab` payload whose declared size matches. The 28,817
missing targets were not fetched. For these paths the manifest records the
pointer OID and declared size, not a fabricated payload hash.

All **197,117 locally accessible images** were read successfully and reported
as **64×64**. All **16 local MP4 payloads** were opened for container metadata;
dimensions, frame rates, frame counts, and durations are in the manifest.
Videos were not fully decoded. The 28,817 missing payloads have no locally
verified media dimensions.

Checkout path sizes are 2–132 bytes because the media paths are LFS pointer
text, not the underlying media sizes. The per-path manifest contains both
checkout size and LFS-declared payload size.

## 5. Directory-label distribution

These are **directory-name candidate counts for media files**, not verified
ground-truth labels or independent video counts.

| Directory label candidate | Media paths |
|---|---:|
| Abuse | 19,373 |
| Arrest | 29,762 |
| Arson | 27,214 |
| Assault | 13,017 |
| Burglary | 47,161 |
| Explosion | 25,263 |
| Fighting | 25,915 |
| NormalVideos | 16,383 |
| RoadAccidents | 2,663 |
| Robbery | 835 |
| Shooting | 7,630 |
| Shoplifting | 7,623 |
| Stealing | 1,984 |
| Vandalism | 1,111 |
| No immediate class directory (`test videos/`) | 16 |

The imbalance is substantial, and counts are dominated by extracted frames.
They must not be interpreted as video-level support or as event labels.

## 6. Duplicate and leakage analysis

The duplicate CSV contains **276 duplicate-identifier groups** and 942
group-member path rows:

- **275 groups / 939 paths** are exact SHA-256 matches of locally accessible
  media bytes. There are **666 excess repeated paths** beyond one occurrence
  per group.
- **One group / three paths** shares an LFS OID, but those payloads are
  unavailable locally. This confirms a repeated declared OID, not locally
  verified duplicate media bytes.
- **Four SHA-256 groups** cross the `train` and `test` path candidates,
  affecting 150 group-member paths. These are confirmed byte-identical
  payloads across the candidate splits.
- **Five SHA-256 groups** occur under more than one directory-label candidate,
  affecting 154 group-member paths. Four of these groups also cross split
  candidates; the fifth is confined to the `train` candidate.
- No exact duplicate video payload with a different filename was found among
  the 16 videos inside the audited `dataset/` root.

The four cross-split hash groups are recorded path-by-path in
[the duplicate/leakage CSV](./phase5_2_duplicate_and_leakage_report.csv).
Their member counts are 65, 81, 2, and 2. The largest two hashes span 11 and
6 directory-label candidates respectively; the CSV carries the full hash,
paths, file sizes, split candidates, and class candidates. The additional
train-only cross-class group has four members.

Filename parsing found **541 distinct frame-series candidates** across
225,934 images. These are based on the `_x264_<frame>` naming pattern only:
none is a verified source-video ID. No such filename candidate was observed
in more than one split candidate. This does **not** establish source-level
independence. Exact cross-split SHA-256 duplicates above remain confirmed
leakage regardless of the filename grouping.

The audit did not perform perceptual matching, re-encode matching, camera or
sequence matching, or full temporal-overlap analysis. A prior Phase 5.1 report
also mentions a repository-root `input_video.mp4` relationship with a sample
video; that repository-root file is outside this run's `dataset/` root and is
not represented as a result in these CSVs.

## 7. Provenance, labels, and annotation readiness

- No annotation or metadata/source-manifest files were found inside the
  audited dataset root.
- All 225,950 media paths retain **unverified** labels, source attribution,
  and annotation status. Class-directory names remain candidates only.
- The 225,950 media paths have no verified temporal annotation level or
  event-boundary evidence. A same-stem file check found no annotations.
- The 541 filename-derived frame-series candidates are not verified source
  groups. No verified source-video groups could be assigned to any split.
- `train/` and `test` path candidates exist, but no validation root is
  present. The 16 sample videos have unknown split and no verified label map.
- The local collection resembles a UCF-Crime-style frame tree, but its exact
  source/version is not established by a local source manifest.

See the separate [license evidence matrix](./phase5_2_license_evidence_matrix.md)
for the previously recorded ATM, Ano-AAD, XD-Violence, and UCF-Crime-like
claims. No external websites were accessed for this Phase 5.2 audit.

## 8. Training-readiness decision

**NO-GO. Mechanical result: `BLOCKED_BY_LICENSE`.** This is the first status
selected by the conservative gate; the report also records the other blockers:

1. License evidence is unverified or restricted use is not authorized.
2. Labels and annotations are unverified, and exact content repeats span
   different directory-label candidates.
3. Four confirmed exact-hash groups cross train/test candidates.
4. 28,817 LFS targets are missing locally.
5. Dataset source provenance, source-video identities, and split assignments
   are unverified.
6. There are no verified source groups by label and split, and no validation
   root.

No sample-size threshold was invented. The utility explicitly leaves
statistical sufficiency for human review. Having many image files does not
establish enough independent source videos, reliable event labels, or legal
permission. The decision and required admission gates are summarized in
[the readiness decision](./phase5_2_readiness_decision.md).

## 9. Limitations and incomplete checks

- The scan covered the full `dataset/` tree and all locally available media
  bytes; it did not cover files outside that root.
- LFS objects not already present locally remain uninspected; none were
  downloaded or hydrated.
- Video inspection used container metadata only. No full video decode,
  detector inference, GPU operation, model metric, or classifier training was
  performed.
- Exact hashes do not find resized, recompressed, cropped, or otherwise
  near-duplicate content.
- Filename-derived frame series do not prove source-video identity or
  independence.
- License claims are transcribed from repository documentation and have not
  been independently checked against owners or authoritative license grants.
- No minimum sample-size or statistical-power threshold was selected.

## 10. Recommended human actions

1. Establish the exact source/version and obtain an authoritative source-video
   and split manifest for the local frame collection.
2. Resolve rights for the underlying recordings and intended training,
   deployment, commercial, attribution, and redistribution uses before any
   use or acquisition.
3. Obtain and review ground-truth labels and video/segment/frame annotations,
   including timestamps and timebase.
4. Resolve all four cross-split duplicate groups and five cross-class groups;
   verify source identities rather than relying on filenames.
5. Decide how to handle the 28,817 missing LFS targets only after separate
   authorization. Do not fetch them as part of this audit.
6. Define scientifically justified source-group sample requirements and
   produce a human-reviewed train/validation/test plan.
7. Request explicit approval before any remediation, acquisition, training,
   or classifier integration.

## 11. Outputs and validation

Generated reports:

- [Dataset manifest CSV](./phase5_2_dataset_manifest.csv) — one row per file,
  relative paths only; no absolute user-specific path was found.
- [Duplicate and leakage report CSV](./phase5_2_duplicate_and_leakage_report.csv).
- [License evidence matrix](./phase5_2_license_evidence_matrix.md).
- [Readiness decision](./phase5_2_readiness_decision.md).
- This full audit report.

The machine-readable aggregate from the same run is the external
`readiness_report.json`; it is not copied into the repository. No files were
committed or staged. Dataset contents, model weights, detector behavior, and
application behavior were not changed.

Validation:

- Complete Python test suite: **169 passed, 2 skipped, 0 failed**. The two
  skips are Windows symlink-creation cases; 14 dependency deprecation
  warnings came from installed Matplotlib/PyParsing.
- New audit tests use small synthetic fixtures only; no real dataset media was
  copied into tests.
- Existing JavaScript test: **2 passed, 0 failed**.
- Python syntax check: **85 files compiled in memory**, without writing
  bytecode.
- `git diff --check`: passed.
- Both copied CSV deliverables were SHA-256 verified byte-identical to the
  external audit outputs.
