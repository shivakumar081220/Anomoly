# Phase 5.5 — Split Approval Report

## Result: BLOCKED — no sample assignments generated

There are no verified source-video identities in the Phase 5.2–5.4 evidence.
The 541 filename-derived frame-series candidates are not verified IDs, and
the 16 MP4 entries have no filename candidate. The generated
`phase5_5_source_provenance_review.csv` contains one pending, unverified
review record for each of the 225,950 media paths. Its `filename_video_candidate`
field contains 541 distinct unverified values; those strings do not create
groups or source identities. No source-level split can be made without
fabricating identities.

| Split-plan field | Current value |
|---|---|
| Status | **BLOCKED** |
| Approval status | `pending` |
| Dataset namespace | Unknown; local collection identity/version unverified |
| Grouping strategy | Verified dataset namespace + verified original source-video ID |
| Planned deterministic seed | `anomoly-phase5.5-v1` |
| Proposed ratio, only for eligible groups without authoritative splits | 70% train / 15% validation / 15% test |
| Verified source-video IDs | 0 |
| Distinct filename-derived candidates | 541; unverified |
| Media entries without a filename candidate | 16 |
| Groups assigned | 0 |
| Samples assigned | 0 |
| Train / validation / test sample counts | No assignments |
| Class distribution by proposed split | Not computable without assignments |
| Split review / approval | Pending; no approval evidence |

The seed is a reproducibility setting for a future proposal, not evidence that
the splitter ran or that any sample has been assigned. If all source and label
evidence is later verified, `build_split_proposal` reuses the Phase 5.4
deterministic source-group splitter. It hashes
`seed + NUL + namespace + NUL + source_video_id`, uses the first four digest
bytes as a fraction in `[0, 1)`, and assigns the proposed 70/15/15 buckets.
Every sample of a verified source ID stays in one split. The proposal is not
class-balanced or a statistical sufficiency claim.

## Existing path-candidate counts (not an approved split)

The following are only the existing directory-derived path candidates:

| Existing path candidate | Media paths | Interpretation |
|---|---:|---|
| `train` | 163,195 | Unverified directory candidate |
| `test` (`Test/`) | 62,739 | Unverified directory candidate |
| Unknown (`test videos/`) | 16 | No verified split |
| `validation` | 0 | No validation root detected |

Directory candidate labels are likewise unverified. These counts must not be
presented as train/validation/test assignment counts or class balance:

| Directory-label candidate | Media paths |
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
| No directory-label candidate | 16 |

## Duplicate-leakage checks

- Four exact-SHA256 groups cross the existing train/test path candidates and
  affect 150 paths. These are confirmed byte-identical groups, not verified
  source-video IDs.
- Five exact-SHA256 groups cross candidate label directories and affect 154
  paths. Four of those groups are also cross-split.
- The Phase 5.4 correction manifest has 157 pending rows: the 154 exact-hash
  cross-class paths and three paths in an unavailable repeated-LFS-OID group.
- No source-level or proposed-split duplicate leakage test can pass until
  verified IDs and assignments exist. The current split-level leakage check
  is therefore **BLOCKED / NOT RUN**, not PASS.

The 150 cross-split exact-hash paths remain tagged in the
[prioritized review queue](./phase5_5_prioritized_review_queue.csv) and
[duplicate approval registry](./phase5_5_duplicate_approval_registry.csv).
No sample is moved, removed, relabeled, or assigned by this report.

## Required before proposing or approving a split

1. Review the source-provenance bundles against authoritative source records;
   enter each verified namespace and original video ID with evidence and
   reviewer decisions.
2. Verify labels and source mappings for the complete intended sample set.
3. Resolve the 150 train/test exact-hash paths and five cross-class groups
   using evidence; do not infer source identity from matching hashes.
4. Re-run the deterministic proposal only with fully verified source IDs,
   labels, and evidence, plus the complete exact-duplicate group inventory.
   The helper blocks if duplicate-group evidence is omitted. Check that each
   duplicate group maps to one split and that every required class has
   coverage.
5. Have a human review the proposal, counts, evidence references, and
   independent source-group sufficiency; record approval separately.

The proposal utility returns `BLOCKED` and an empty assignment map whenever
source IDs, labels, evidence, partition coverage, or duplicate-group checks
are incomplete. This report does not authorize Phase 6 training.
