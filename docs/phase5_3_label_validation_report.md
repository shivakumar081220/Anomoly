# Phase 5.3 — Label Validation

## Outcome

**No ground-truth labels were verified.** Phase 5.2 records 225,950 media
paths, all with `label_status=unverified`. The class directory names are
preserved only as candidate labels. No authoritative label guide, verified
source/version mapping, or annotation metadata was found in the audited
dataset root.

Evidence: [Phase 5.2 full audit report](./phase5_2_full_dataset_audit_report.md),
Sections 3, 5, and 7; [Phase 5.2 manifest](./phase5_2_dataset_manifest.csv),
`class` and `label_status` columns.

## Directory-label candidates

Counts are media paths, not source videos, independent samples, or verified
event-category counts.

| Directory-name candidate | Media paths |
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
| No class directory candidate | 16 |

The 16 unlabeled-by-directory entries are videos under `test videos/`; the
Phase 5.2 audit did not verify their split or labels. The count range is
imbalanced, and frame counts cannot establish class balance at the source
video level.

## Consistency and ambiguity

- The streaming manifest review found no case-only conflicts among immediate
  directory-label candidates.
- No authoritative taxonomy was available, so missing or unexpected
  semantic classes cannot be determined. The proposed categories in the
  training plan are planning notes, not an approved taxonomy.
- Five confirmed SHA-256 duplicate groups span multiple directory-label
  candidates and affect 154 paths. This confirms content repetition across
  candidate labels, **not** which label is correct. Four groups also cross
  train/test path candidates.
- The existing directory distribution includes `NormalVideos` alongside
  event-name folders; it is not evidence that the files have reliable
  normal/anomaly or event labels.

Evidence: Phase 5.2 duplicate report, `group_class_candidates` and `sha256`
fields; Phase 5.2 full audit report, Sections 5 and 6.

## Automated validation performed

`training/dataset_verification.py` streams the Phase 5.2 manifest and:

- counts observed directory-label candidates without promoting them;
- detects case-only category spelling conflicts;
- compares against an explicitly supplied taxonomy only when a caller
  supplies one; and
- reports the comparison as caller-supplied, not authoritative by default.

For this dataset no verified taxonomy was supplied. No files were
automatically relabeled or excluded.

## Human actions required

Obtain the exact source/version's label definitions and file-level mapping;
verify normal/anomaly semantics, event-category definitions, ambiguous
examples, and multi-label cases; reconcile the 154 cross-class duplicate
paths; and record the evidence and reviewer decision before considering any
labels usable.
