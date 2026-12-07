# Phase 5.2 — Training Readiness Decision

## Decision

**NO-GO for event-classifier training.**

Mechanical gate status: **`BLOCKED_BY_LICENSE`**. The gate selects this status
first; it does not mean licensing is the only blocker.

## Evidence

- Full inventory: 225,952 regular files, including 225,950 media paths.
- Accessible media: 197,117 images and 16 videos; 28,817 LFS targets are
  missing locally.
- 275 duplicate groups have exact SHA-256 matches among accessible payloads.
  One additional group has three repeated LFS OIDs whose payloads are
  unavailable for byte verification.
- Four confirmed SHA-256 groups cross the `train` and `test` path candidates;
  five confirmed SHA-256 groups appear under multiple directory-label
  candidates.
- No annotations, source manifest, verified labels, verified source-video
  IDs, verified split assignments, or validation root were found.
- 541 filename-derived frame-series candidates are not verified recordings
  or independent source groups.
- Dataset source/version and usage rights, including rights in underlying
  video, remain unresolved.

## Required before any training request

1. Verify dataset identity, version, and file-to-source provenance with an
   authoritative source manifest.
2. Obtain authoritative rights covering the underlying recordings and the
   intended training/deployment purpose, commercial use, attribution,
   derivatives, and redistribution.
3. Verify normal/anomaly and event labels, annotation level, timestamps, and
   timebase. Directory names are not ground truth.
4. Verify source-video/camera groups and original split assignments; keep each
   source group in one split and resolve all cross-split and cross-class
   duplicate groups.
5. Decide—only after separate authorization—whether missing LFS objects are
   needed and may be acquired.
6. Establish a validation partition and have a human determine adequate
   independent source-group counts per class. No statistical minimum is
   invented by this audit.
7. Obtain explicit approval before dataset remediation, acquisition, model
   training, evaluation, or integration.

The gate never launches training. This decision does not claim model
accuracy, classifier readiness, or improved anomaly detection.
