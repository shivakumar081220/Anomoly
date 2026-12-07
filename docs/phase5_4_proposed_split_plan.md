# Phase 5.4 — Proposed Train/Validation/Test Plan

## Status: procedure only; no sample assignments

The current dataset cannot receive a defensible source-group split:

- `train` and `Test` path names are unverified split candidates.
- No validation root exists.
- There are 541 filename-derived candidates but zero verified source-video
  IDs.
- All media labels and source provenance remain unverified.
- Four exact-hash groups cross train/test candidates (150 member paths).
- The 16 sample MP4s have unknown split and source-video relationship.

Accordingly, the proposed split field is
`unassigned_pending_source_verification` for all 225,950 media rows in the
[label review manifest](./phase5_4_label_review_manifest.csv). This is
intentional: producing actual assignments now would treat unsupported
filename and directory inferences as verified truth.

## Proposed reproducible procedure

1. **Freeze evidence first.** Review provenance, license, labels, and
   annotations. Create a versioned source crosswalk mapping each frame/clip
   to an authoritative source-video ID. Resolve ambiguous source identity
   before split assignment.
2. **Adjudicate duplicates.** Review every row in the
   [dataset correction manifest](./phase5_4_dataset_correction_manifest.csv).
   No exact-hash group may straddle partitions. Resolve cross-class labels
   using source evidence; do not automatically discard one copy.
3. **Keep source groups atomic.** All samples from a verified recording,
   including repeated frames and clips, must share one partition. Retain
   authoritative original train/validation/test assignment when documented.
4. **For sources without official partitions**, use the fixed-seed
   source-group hash procedure documented in the
   [provenance report](./phase5_4_source_video_provenance_report.md): default
   seed `anomoly-phase5.4-v1`, with proposed 70/15/15 train/validation/test
   buckets. The ratio is a proposal only, not a statistical adequacy claim.
5. **Validate coverage and leakage.** Require at least one independently
   sourced group for each verified label in each partition as a mechanical
   nonempty check; flag rather than silently rebalance any missing label.
   Re-run exact duplicate and source-group overlap checks against the frozen
   manifest. Human reviewers must determine whether the independent groups
   are sufficient for evaluation.
6. **Version, review, and freeze.** Store the source crosswalk, assignment
   seed/rule, evidence, reviewer decisions, counts, and resulting manifest
   hash. Any later change creates a new proposal/version.

The utility function
[`propose_deterministic_group_splits`](../training/dataset_remediation.py)
implements the deterministic mapping and requires verified source IDs,
verified labels, and evidence. It refuses to return a split if any label is
missing from a partition. Tests use synthetic IDs only.

## Current assignment result

**No assignments generated.** The source-group and label evidence required by
the procedure does not exist in the current reviewed artifacts. Hash matches
confirm duplicate bytes but do not prove that the bytes came from the same
source recording. No split correction or remediation was performed.
