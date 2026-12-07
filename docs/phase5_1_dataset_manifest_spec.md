# Phase 5.1 — Dataset Integrity Audit: Manifest & Run Specification

## Safety and scope

`training/dataset_integrity_audit.py` is a read-only local audit utility. It:

- Enumerates files under one selected dataset root.
- Reads Git LFS pointer text and checks only the local Git LFS object store.
- Does not run `git lfs pull`, fetch, download, train, move, rename, delete, or
  relabel files.
- Hashes hydrated files using streaming SHA-256. For available LFS image/video
  payloads, it checks the pointer-declared size and verifies the cached
  payload SHA-256 against its OID once per unique OID. LFS pointers are never
  treated as media bytes.
- Reads image headers and verifies image structure with Pillow. For videos,
  it queries OpenCV container metadata only; it does not loop over video
  frames.
- Writes reports only to a caller-selected directory outside both the
  repository and dataset root. It refuses to overwrite output files.

Point `--root` at the dataset directory, not the whole repository. An audit
output directory should be new or contain none of the four reserved output
names. Keep generated manifests and reports outside Git unless their
publication is explicitly approved.

## Windows PowerShell

From the clean `chore/phase4-clean-sync` repository root:

```powershell
$output = Join-Path $env:LOCALAPPDATA (
    "Anomoly\dataset-audits\run-" + (Get-Date -Format "yyyyMMdd-HHmmss")
)
python -m training.dataset_integrity_audit `
    --root ".\dataset" `
    --output-dir $output
```

The default `--format csv` uses deterministic traversal and writes a
row-oriented manifest without retaining all file records in memory. It still
keeps compact duplicate/source indexes for exact leakage analysis. To
explicitly use the original in-memory JSON format for small datasets:

```powershell
python -m training.dataset_integrity_audit `
    --format json `
    --root ".\dataset" `
    --output-dir $output
```

The tool discovers the local Git common directory to find its `lfs\objects`
store. To specify a known local object store explicitly:

```powershell
$commonGitDir = git rev-parse --git-common-dir
$lfsObjects = Join-Path $commonGitDir "lfs\objects"
python -m training.dataset_integrity_audit `
    --root ".\dataset" `
    --lfs-object-dir $lfsObjects `
    --output-dir $output
```

No dependency installation is needed for this audit. Pillow and OpenCV are
already project dependencies. If either import is unavailable, the inventory
still records files and hashes but marks the corresponding media metadata as
`unavailable_dependency`.

The four CSV-mode output files are:

| File | Contents |
|---|---|
| `dataset_manifest.csv` | One row per file with relative path, type, provenance/license/label/split status, LFS pointer/cache facts, hashes, media metadata, and errors |
| `duplicate_report.csv` | Per-path exact SHA-256/LFS-OID duplicate findings and filename-suspected or verified source-video split overlaps |
| `review_list.csv` | Counts and example paths for unresolved provenance, labels/annotations, licenses, splits, unreadable files, and duplicate/leakage cases |
| `readiness_report.json` | Inventory aggregates, readiness status, blockers, verified source-group counts by class/split, and the explicit no-training flag |

The output is deterministic for the same file tree and review configuration;
it includes no run timestamp. Relative media paths use `/` separators on
every platform. The explicit `--format json` mode retains the original
four-JSON-file schema and materializes all file records, so use CSV mode for
large trees.

## Manifest field reference

Each row in `dataset_manifest.csv` represents one file path and contains:

| Field | Meaning |
|---|---|
| `relative_path` | Dataset-root-relative path with `/` separators; no absolute user-specific path |
| `file_type` | Inventory category: `image`, `video`, `annotation`, `metadata`, or `other` |
| `file_size_bytes`, `payload_size_bytes` | Checkout size and expected/observed payload size; an LFS pointer's checkout size is pointer text |
| `dataset_source`, `source_url`, `source_status`, `license_status` | Source URL/name are included only when source evidence is marked `verified`; license remains `unverified` by default |
| `split`, `split_status`, `class`, `label_status` | Directory-derived split and class are candidates unless human evidence verifies them |
| `lfs_pointer_status`, `lfs_oid`, `lfs_declared_size_bytes`, `lfs_object_status`, `local_payload_available` | Separates valid/malformed pointers from locally available objects and actual payload bytes |
| `sha256`, `sha256_basis`, `duplicate_group_id` | Actual media SHA-256 when bytes are locally accessible; an unavailable LFS target remains represented by its OID, not a fabricated payload hash |
| `source_video_id`, `source_video_id_candidate`, `source_video_id_status` | Verified IDs remain separate from filename-derived candidates |
| `annotation_availability`, `annotation_status`, `annotation_level` | Same-stem annotations are candidates only; annotation semantics require human evidence |
| `metadata_status`, dimensions, FPS, frame count, duration | Image/video metadata when locally available; no video frame loop is performed |
| `is_symlink`, `is_regular_file`, `evidence_confidence_notes`, `error` | Symlinks and special files are not read; notes distinguish path candidates and missing local payloads |

`readiness_report.json` includes total paths, regular files/directories,
symlinks, empty directories, missing expected split roots, class-folder
candidate counts, extension and LFS-state counts, media accessibility,
duplicate-group counts, scan errors, and the readiness decision.
`class_folder_candidate_counts` are not ground-truth class counts.

LFS payload states distinguish `missing`, `store_unavailable`, `size_mismatch`,
`hash_mismatch`, `unsafe_symlink`, `not_a_file`, `unreadable`,
`present_size_matches`, and `present_and_hash_verified`. A missing local
object is reported; the utility never attempts to retrieve it.

## Human review configuration

Without a review file, source, license, labels, annotations, split assignments,
and source-video identifiers remain unverified. A review file is an explicit
human assertion, not an automatic data-discovery mechanism. Keep its evidence
specific and auditable; do not mark a field verified from a Kaggle license
category or a filename guess alone.

Pass the review file with `--review-config .\dataset-review.json`. A minimal
shape is:

```json
{
  "schema_version": 1,
  "datasets": {
    ".": {
      "source_name": "Reviewed source/version",
      "source_url": "https://example.invalid/source",
      "source_status": "verified",
      "source_evidence": "Exact source and version evidence reviewed by a person.",
      "license_decision": "unverified",
      "license_evidence": null,
      "license_attribution": "unknown",
      "commercial_use": "unknown",
      "redistribution": "unknown",
      "license_purpose": null,
      "license_purpose_authorized": false,
      "labels_status": "unverified",
      "label_evidence": null,
      "annotation_status": "unverified",
      "annotation_level": "unknown",
      "annotation_evidence": null,
      "split_status": "unverified",
      "split_evidence": null,
      "source_video_id_status": "unverified",
      "source_video_id_evidence": null,
      "source_video_id_regex": null
    }
  }
}
```

Allowed `license_decision` values are `approved`, `restricted`, and
`unverified`. `approved`/`restricted` require `license_evidence`. A restricted
license clears the mechanical license gate only when
`license_purpose_authorized` is `true` and `license_purpose` describes the
reviewed permitted purpose. This is not a legal determination.

Verified source, label, annotation, split, and source-video-ID values require
their corresponding evidence string. An `approved` or `restricted` license
also requires documented attribution, commercial-use, and redistribution
terms; a restricted license clears the gate only for a documented, authorized
purpose. Annotation level must be `video`, `segment`, or `frame`. A
configured source-video regex must contain a named `source_id` capture group.
Path prefixes use dataset-root-relative `/` separators; the most specific
matching prefix applies. The built-in
`<source>_x264_<frame>` filename parse remains only a candidate until reviewed.

Do not include fabricated values. Unknown source, split, label, annotation,
or license information must remain `null`, `unknown`, or `unverified`.

## Duplicate and leakage semantics

- **Exact confirmed duplicate:** identical SHA-256 for hydrated media or the
  same LFS OID for LFS media. LFS cache contents, when present, are verified
  against the pointer hash before metadata is read.
- **Cross-split duplicate:** one exact identifier occurs in at least two
  recognized path split candidates. This is a confirmed payload overlap.
- **Cross-class duplicate:** one exact identifier occurs under multiple
  immediate directory-label candidates. This is a confirmed content repeat;
  whether multiple labels are valid is a human question.
- **Filename-suspected source overlap:** a parsed source candidate appears
  under more than one split candidate. It is not a confirmed source-video
  identity until reviewed.
- The tool does not detect perceptual/near duplicates or common camera
  sequences that have different bytes and filenames.
- The tool never moves, deletes, relabels, or automatically excludes a file.

## Training-readiness gate

The status values are `READY_FOR_REVIEW`, `NOT_READY`,
`BLOCKED_BY_LICENSE`, `BLOCKED_BY_LABELS`, and
`BLOCKED_BY_SPLIT_LEAKAGE`. The report includes all known blockers even though
one status is selected:

1. No media yields `NOT_READY`.
2. Any unavailable/corrupt LFS payload or uninspectable media yields
   `NOT_READY`, unless a higher-priority license, label, or leakage blocker
   determines the single displayed status.
3. Any unverified license or restricted purpose without explicit human
   authorization yields `BLOCKED_BY_LICENSE`.
4. Unverified/missing labels or annotation level, or exact duplicates across
   directory labels, yields `BLOCKED_BY_LABELS`.
5. Exact cross-split duplicates or source-video split overlaps yield
   `BLOCKED_BY_SPLIT_LEAKAGE`.
6. Unverified source provenance, split/source IDs, or no mechanically
   possible train/validation/test source-group split yields `NOT_READY`.
7. Only a dataset meeting the mechanical evidence checks yields
   `READY_FOR_REVIEW`.

For the mechanical three-way split check, the tool requires at least one
verified independent source group per label in each of train, validation, and
test. This is only a nonempty-partition check. Adequate sample counts,
statistical power, class balance, acceptable quality, and permission to train
remain human decisions. No readiness outcome starts a training job.

## Limitations and review procedure

- Exact hashes do not identify re-encoded, resized, cropped, or temporally
  overlapping clips.
- Directory labels and recognized path components are not ground truth or
  verified splits.
- Same-stem annotation lookup is a candidate association, not semantic
  validation. Annotation formats and timebases are not parsed.
- Video metadata depends on the local OpenCV build and container index; no
  complete video decode is performed.
- A `READY_FOR_REVIEW` result is not legal approval, model approval, or a
  claim of expected accuracy.
- Review every item in `review_list.json`; compare all duplicate paths, verify
  original source IDs and label semantics, and retain supporting evidence.
  Update a human-reviewed configuration only after those checks. The current
  gate does not waive duplicate groups; a confirmed cross-split duplicate
  remains blocked until a separately approved data-preparation step produces
  a corrected, source-isolated audit root. This tool itself never excludes or
  alters a source file. Rerun into a new output directory so prior results are
  preserved.

The intended small-fixture tests are in
[tests/test_dataset_integrity_audit.py](../tests/test_dataset_integrity_audit.py).
Generated reports are not checked into Git by default.