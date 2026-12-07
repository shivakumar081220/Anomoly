# Phase 5.4 — Source-Video Provenance and Grouping

## Finding

**No verified source-video identities or source groups are available.** The
Phase 5.2 manifest records 225,934 images with 541 distinct
filename-derived source candidates. They are only naming-pattern candidates,
not source IDs. All 225,950 media rows have unverified source-video identity;
the 16 MP4 files have no filename candidate and an unknown split.

The candidates fall under the existing `train` (342 candidates) and `Test`
(199 candidates) path roots, with no candidate appearing under both. The
directory-derived split is unverified, so this is not evidence that the
underlying recordings are independent. None of the candidate names spans
more than one candidate class in the manifest; that does not verify that the
name maps to one real recording.

Evidence: [Phase 5.2 full audit report](./phase5_2_full_dataset_audit_report.md),
Sections 3, 6, and 7; [Phase 5.2 manifest](./phase5_2_dataset_manifest.csv),
`source_video_id`, `source_video_id_candidate`, and split columns.

## Why the current names cannot be promoted

- The `_x264_<frame>` filename pattern is not an authoritative source
  manifest and may encode extraction or renaming conventions.
- The 541 candidates have no recorded mapping to original video IDs, owners,
  versions, camera sequences, or acquisition records.
- Four exact-hash groups cross train/test path candidates, even though no
  filename candidate itself crosses those path roots.
- The 16 sample videos cannot be linked to frame candidates by the current
  manifest.
- No local source manifest or annotation metadata was found in the Phase 5.2
  inventory.

The candidate names remain searchable evidence in the
[label review manifest](./phase5_4_label_review_manifest.csv). They are not
populated as verified IDs in the [correction manifest](./phase5_4_dataset_correction_manifest.csv).

## Verified grouping strategy for a future reviewed manifest

Before any split planning, a human must create a source crosswalk that
contains, at minimum:

1. Dataset/source namespace and exact release/version.
2. Original source-video identifier, supported by the source's manifest or
   another authoritative record.
3. A documented mapping from each relative frame/video path to that source
   ID, including frame index or time interval where available.
4. Original split and label evidence, retained separately from directory
   candidates.
5. Evidence reference, reviewer, review date, and unresolved/ambiguous state.

Normalize IDs only within their verified dataset/source namespace. Group all
frames, clips, duplicate paths, and temporal segments for the same recording
before assigning a split. Do not infer identity from hash equality: identical
frames confirm equal bytes, not necessarily common recording provenance.
Where a verified source ID cannot be assigned, keep the sample ungrouped and
out of source-independent evaluation until review; do not silently treat
filename candidates as independent groups.

## Reproducible assignment rule

If authoritative original splits are verified, preserve them. For sources
without an official split, the companion utility
[`propose_deterministic_group_splits`](../training/dataset_remediation.py)
accepts only records with verified source IDs, labels, and evidence. It
calculates:

```text
fraction = uint32_be(SHA256(seed + NUL + source_namespace + NUL + source_video_id)[0:4]) / 2^32
train      if fraction < 0.70
validation if fraction < 0.85
test       otherwise
```

The default seed is `anomoly-phase5.4-v1`. A source ID maps to exactly one
partition, so all samples in that group stay together. The proposal is
deterministic, not class-balanced or statistically validated; it refuses to
return an assignment if any verified label has no group in one of the three
partitions. The 70/15/15 ratio is a planning proposal from the existing
[event-classifier training plan](./phase5_event_classifier_training_plan.md),
not an approved or validated split for this dataset.

The current data fails the function's verified-input requirements. No
sample-level split assignments were generated. No minimum statistical sample
size is invented.
