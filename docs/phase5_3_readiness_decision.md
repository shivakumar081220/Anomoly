# Phase 5.3 — Training Readiness Decision

## Decision: NO-GO

Do not train or evaluate an event classifier on the current local collection.
Phase 5.2's mechanical status is **`BLOCKED_BY_LICENSE`**; provenance,
labels/annotations, source-group separation, duplicate leakage, and missing
local payloads are additional blockers. No accuracy or model-quality claim
is made.

## Findings driving the decision

1. **Rights are unresolved.** No license is independently verified for the
   local collection or underlying recordings. ATM has conflicting recorded
   license claims; Ano-AAD has an unverified restricted-use claim; XD-Violence
   rights remain unclear.
2. **Provenance is unverified.** The local collection has no source/version
   or acquisition manifest. Four other candidate sources were not identified
   in the audited tree.
3. **Labels are not ground truth.** All 225,950 media paths have unverified
   labels; the 14 class directory names are candidates only. Sixteen videos
   have no class directory candidate.
4. **Annotations are absent from the audited tree.** No annotation, metadata,
   or source-manifest files were found; annotation level and temporal
   boundaries are unknown.
5. **Leakage is confirmed at the byte level.** Four exact-hash groups cross
   train/test path candidates (150 member paths), and five groups cross
   candidate class directories (154 member paths). This does not prove common
   source-video identity, which remains unknown.
6. **Independent groups and a valid three-way split are not established.**
   There are 541 filename-derived candidates but zero verified source-video
   IDs; no validation root exists.
7. **Local data is incomplete.** 28,817 LFS media targets were unavailable
   during the Phase 5.2 audit. They were not fetched or hydrated.
8. **Class/path counts do not measure independent samples.** The counts are
   dominated by extracted frames and are imbalanced; no statistical
   sufficiency threshold is invented.

Evidence: [Phase 5.2 full audit report](./phase5_2_full_dataset_audit_report.md),
[license matrix](./phase5_2_license_evidence_matrix.md), and
[Phase 5.2 readiness decision](./phase5_2_readiness_decision.md); Phase 5.3
details are in the [provenance](./phase5_3_provenance_report.md),
[license](./phase5_3_license_verification_report.md),
[label](./phase5_3_label_validation_report.md),
[annotation](./phase5_3_annotation_validation_report.md), and
[split](./phase5_3_split_verification_report.md) reports.

## Requirements before a future training request

- Verify exact source/version, acquisition record, and file-to-source
  provenance with authoritative evidence.
- Resolve rights for the underlying recordings and intended training/use,
  including commercial use, attribution, derivatives, and redistribution.
- Obtain authoritative label definitions and annotations; verify label
  level, timestamps/timebase, ambiguous cases, and normal/anomaly meaning.
- Verify original split assignments and source-video/camera groups.
- Review every confirmed duplicate group and resolve cross-split and
  cross-class cases under a separately approved data-preparation process.
- Establish train, validation, and test partitions by independent source
  group. A human must determine adequate group counts per class; this review
  does not invent a statistical threshold.
- Decide separately whether missing LFS content may be acquired; no download
  or hydration is authorized by this decision.
- Obtain explicit user approval before any remediation, acquisition,
  training, evaluation, or integration.

This is an audit decision only. It never launches training and does not
authorize Phase 6.
