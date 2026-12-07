# Phase 5.3 — Split and Leakage Verification

## Outcome

**Source-level split independence is not established.** `train` and `Test`
are directory-derived split candidates; there is no validation root, and the
16 videos under `test videos/` have an unknown split. No source-video IDs
were verified. Four exact SHA-256 duplicate groups cross the train/test
candidates, confirming byte-identical media content across those candidate
roots.

Evidence: [Phase 5.2 full audit report](./phase5_2_full_dataset_audit_report.md),
Sections 3 and 6; [Phase 5.2 duplicate report](./phase5_2_duplicate_and_leakage_report.csv).

## Split inventory

| Directory-derived split candidate | Media paths | Status |
|---|---:|---|
| train | 163,195 | Unverified path candidate |
| test (`Test/`) | 62,739 | Unverified path candidate |
| unknown (`test videos/`) | 16 | No verified split assignment |
| validation | 0 | No validation root detected |

The split names are directory evidence, not proof of the original source
split or a leakage-safe grouping. The Phase 5.2 inventory covered the full
local `dataset/` root; this phase summarized its existing full manifest and
duplicate report rather than rescanning or changing media.

## Confirmed duplicate content

The duplicate report has 276 identifier groups and 942 member-path rows:

- **275 groups / 939 paths** have exact SHA-256 matches of accessible media
  bytes. This is confirmed byte-identical content.
- **One group / three paths** repeats an LFS OID while payloads are
  unavailable. This confirms repeated pointer identifiers, not locally
  verified duplicate media bytes.
- **Four SHA-256 groups** cross train/test candidates and affect 150
  group-member paths. Their member counts are 65, 81, 2, and 2.
- **Five SHA-256 groups** cross candidate class directories and affect 154
  group-member paths. Four of these groups are also cross-split.
- The four train/test group IDs begin `d42b74f98e35`, `55afd54c0ce1`,
  `9dbc8832526c`, and `ba51f2579206`. Full hashes and every member path are
  in the Phase 5.2 duplicate CSV.
- No exact duplicate video payload with a different filename was reported
  among the 16 videos inside the audited root.

Exact hash matches establish repeated bytes, not shared source-video
identity. Cross-class duplicates require label review and must not be
silently treated as mislabeled or removed.

## Source/frame-series relationships

The Phase 5.2 manifest contains 541 distinct filename-derived frame-series
candidates based on naming patterns. None is a verified source-video ID.
No filename-derived candidate was reported across multiple split
candidates, but that does not establish independence. Different names,
re-encodes, crops, or temporal overlap can still relate to the same source.
The 16 videos have no verified relationship to the frame candidates.

No perceptual matching, source-video matching, camera/sequence grouping, or
temporal-overlap analysis was performed. Any source-video overlap remains
unresolved, not confirmed by filename similarity alone.

## Human actions required

Obtain the original source/split manifest and verified recording or
camera/sequence identifiers. Keep all frames and clips from one source group
in one partition. Review all cross-split and cross-class duplicate groups
with their source evidence, establish a validation partition, and rerun a
read-only audit on a separately authorized corrected dataset version if
needed. Do not move, delete, rename, or relabel data as part of this report.
