# Phase 5.4 — Duplicate Resolution Investigation

## Result

All four exact-SHA256 train/test candidate groups and all five cross-class
groups were investigated from the Phase 5.2 duplicate report. **No
remediation was applied.** The exact byte matches are confirmed; their
ground-truth labels and source-video relationships are not.

The [dataset correction manifest](./phase5_4_dataset_correction_manifest.csv)
contains one proposal row per affected path for all five cross-class groups
(154 paths) plus the unavailable repeated-LFS-OID group (3 paths). The
[label review manifest](./phase5_4_label_review_manifest.csv) includes every
media path in the Phase 5.2 inventory.

## Four confirmed cross-split groups

| SHA-256 prefix | Members | Candidate splits | Directory-label candidates | Cached image content review |
|---|---:|---|---|---|
| `d42b74f98e35` | 65 | train, test | 11: Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, NormalVideos, RoadAccidents, Shooting, Stealing | 64×64 RGB; one color, all black |
| `55afd54c0ce1` | 81 | train, test | 6: Abuse, Arrest, Arson, Burglary, Explosion, Fighting | 64×64 RGB; 2 colors, 4,032/4,096 pixels black |
| `9dbc8832526c` | 2 | train, test | Arrest, Shoplifting | 64×64 RGB; 48 colors, most common color 826/4,096 pixels |
| `ba51f2579206` | 2 | train, test | Arson, Shoplifting | 64×64 RGB; one color, all gray |

Together these groups affect **150 member paths**. Example members are
`Test/Arson/Arson010_x264_1340.png` and
`train/Abuse/Abuse038_x264_0.png` in the first group;
`Test/Explosion/Explosion025_x264_440.png` and
`train/Burglary/Burglary008_x264_3680.png` in the second.
The complete member list, per-path hash, candidate class/split, and size are
in the correction manifest and the [Phase 5.2 duplicate CSV](./phase5_2_duplicate_and_leakage_report.csv).

## Fifth cross-class group (train-only)

| SHA-256 prefix | Members | Candidate split | Directory-label candidates | Cached image content review |
|---|---:|---|---|---|
| `bd6f9919a46b` | 4 | train | Arrest, Arson | 64×64 RGB; 2 colors, 4,077/4,096 pixels black |

Example members are `train/Arrest/Arrest015_x264_0.png` and
`train/Arson/Arson017_x264_0.png`. This is a confirmed repeated-payload and
candidate-label conflict, but is **not** a train/test overlap.

## Cached-payload inspection and confidence

For the five SHA-256 groups, the corresponding objects were already present
in the local Git LFS cache. Their bytes were read without running Git LFS,
hydrating dataset paths, or downloading data. Each cached payload's SHA-256
matched the recorded group hash. All five decoded as 64×64 RGB images, with
the pixel statistics above. The uniform/near-uniform images may indicate
extraction or placeholder artifacts, but this is a hypothesis for a human
review—not proof of mislabeling or corruption.

The duplicate CSV's `file_size_bytes` is the 128-byte LFS pointer checkout
size, not the media payload size. Cached payload sizes for these five groups
were 173, 174, 394, 221, and 222 bytes respectively.

## Separate unavailable-OID group

One additional group has three paths:

- `train/Arson/Arson052_x264_1330.png`
- `train/Arson/Arson052_x264_1340.png`
- `train/Arson/Arson052_x264_1350.png`

The pointer OID repeats, but its payload was unavailable in the Phase 5.2
audit. This is a confirmed repeated identifier only, **not** byte-verified
duplicate media. It is included in the correction manifest for pointer and
source-provenance review; it was not hydrated or retrieved.

## Proposal for each affected sample

1. Keep all original files and labels unchanged.
2. Human reviewers inspect the source annotation/provenance, label evidence,
   and original recording for every row in the correction manifest.
3. If two paths are verified as the same source frame, retain the
   source-authoritative label and record the relationship in a reviewed
   correction manifest; do not make a label decision from directory names.
4. If the hashes identify uniform frames or extraction artifacts, verify the
   original frame-extraction process and source video before deciding whether
   those paths are usable.
5. Hold all 150 cross-split member paths out of any proposed split until
   source identity and disposition are reviewed. Keep an entire verified
   source group in one split.
6. Leave the three unavailable-OID paths unresolved until their source and
   payload status can be reviewed under separately approved access.

The CSV marks every row `change_authorized=false`, `review_status=pending`,
and proposed label/source/split as unknown or unassigned. **No duplicate was
removed, moved, renamed, or relabeled.**

Evidence: [Phase 5.2 full audit report](./phase5_2_full_dataset_audit_report.md),
Section 6; [Phase 5.3 split verification](./phase5_3_split_verification_report.md).
