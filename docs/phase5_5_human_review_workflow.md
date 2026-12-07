# Phase 5.5 — Human Review Workflow

## Purpose and safety boundary

This workflow records evidence, human decisions, and separate approval status.
It does not edit, delete, move, relabel, download, or hydrate dataset files; it
does not train a model. Automatically detected risk, human-reviewed evidence,
and human-approved correction are separate fields and states. No sample is
claimed to have been visually reviewed.

The generated ledgers are:

- `phase5_5_prioritized_review_queue.csv` — one record per media path
  (225,950 rows).
- `phase5_5_source_provenance_review.csv` — one record per media path
  (225,950 rows); 541 distinct filename-derived candidate values and 16
  entries without a filename candidate.
- `phase5_5_duplicate_approval_registry.csv` — all 157 Phase 5.4 proposals.
- `phase5_5_license_verification_registry.csv` — the five source candidates
  recorded in the Phase 5.3 evidence registry.

All paths in these ledgers are relative to the project. `sample_id` is the
SHA-256 of the normalized relative path; it is an identifier, not evidence
about file content.

## Review priority

Priority is assigned using existing Phase 5.2–5.4 evidence. Lower rank is
reviewed first. `risk_categories` preserves all detected categories, even
when a higher-priority category determines the row's primary queue position.

| Rank | Primary category | Records |
|---:|---|---:|
| 1 | Cross-class exact-hash duplicate | 154 |
| 2 | Train/test exact-hash overlap, not already ranked higher | 0 |
| 3 | Unavailable or unverifiable payload | 28,817 |
| 4 | Ambiguous or missing directory-label candidate | 16 |
| 5 | Routine validation | 196,963 |

The 150 train/test-overlap paths are included in the 154 cross-class records;
they are still tagged as train/test risks. Therefore the priority-2 count is
zero unique records, not zero detected leakage. The three unavailable repeated
LFS-OID paths are included in priority 3. Priority 5 means no higher-priority
mechanical finding was recorded; it does **not** mean the sample is verified.

## Review and approval states

Allowed review decisions are exactly:

- `pending`
- `confirmed_correct`
- `confirmed_incorrect`
- `needs_more_evidence`
- `excluded_pending_authorization`

New records start with `review_decision=pending`, empty reviewer identity,
notes, timestamp, and human evidence reference. `approval_status` starts as
`pending`. A review decision never changes approval status and never applies a
proposed correction. The duplicate registry supports the separate approval
states `pending`, `approved`, and `rejected`; approval requires a completed
human review, reviewer identity/role, timezone-aware timestamp, and an
evidence reference. Even an approved duplicate action remains a ledger entry:
the `change_authorized` field remains `false`, and no dataset operation is
performed in Phase 5.5.

`review_history_json` is an append-only list of review and approval events.
Do not replace earlier events when recording a new decision.

## Registry field guide

### Prioritized review queue

Each row includes a stable review/sample ID, relative path, existing
directory-label candidate, primary priority and all risk categories, reason,
evidence references, duplicate group IDs, and payload availability. The
separate `detected_risk_status`, `human_reviewed_evidence_status`,
`review_decision`, `human_reviewed_evidence_reference`,
`human_approved_correction`, and `approval_status` columns prevent automatic
findings from being represented as human review or approval.

### License verification registry

`license_name` is blank until supported by authoritative reviewed evidence;
`license_name_claim` preserves only the claim already recorded in Phase 5.3.
Commercial, research, and redistribution permissions are all `UNKNOWN` in
the initial registry. A recorded URL, dataset-card statement, citation
request, or README is not treated as a verified grant. Record source evidence,
attribution requirements, restrictions, reviewer decision and evidence,
reviewer identity/role/time, and a separate approval record. `UNKNOWN` is not
permission.

`training.dataset_approval.validate_license_record` rejects incomplete
verified records. `license_permits_use` returns true only for a verified,
evidenced, approved record with an explicit `PERMITTED` value for the
requested use.

### Source provenance review

`filename_video_candidate` is a naming-pattern candidate only. Candidate
values are repeated on individual sample records; the repeated string does
not group samples or establish source identity. The human reviewer must
supply the original video identifier, verified dataset/source namespace,
original source filename, source documentation, and evidence reference for
each supported mapping. The source ID is usable for grouping only after the
review decision and evidence establish that mapping. Do not combine
candidates from unrelated source namespaces.

### Duplicate approval registry

The 157 rows retain the Phase 5.4 proposal in `phase5_4_proposed_action`.
`proposed_action` starts as `needs_manual_review`; this is not an approved
remediation. Available actions are `keep_sample`,
`remove_duplicate_pending_authorization`,
`correct_label_pending_authorization`, `move_split_pending_authorization`,
and `needs_manual_review`. Record the review decision first, then separately
approve or reject the proposal with evidence. No action mutates dataset
content.

## Recording decisions with the utility

Generate the ledgers once from the existing audit artifacts:

```powershell
python -m training.dataset_approval `
  --manifest .\docs\phase5_2_dataset_manifest.csv `
  --corrections .\docs\phase5_4_dataset_correction_manifest.csv `
  --evidence-registry .\docs\phase5_3_evidence_registry.json `
  --output-dir .\docs `
  --dataset-root .\dataset
```

Generation refuses to overwrite an existing Phase 5.5 output and refuses an
output directory inside the dataset root. To record a later human review,
use `record_review_in_csv` with the appropriate stable key:

- queue: `review_id`
- provenance: `provenance_review_id`
- duplicate: `correction_id`

For a source-identity decision, use `record_provenance_identity_in_csv` with
the sample's original video identifier, verified namespace, original source
filename, source documentation, evidence reference, and reviewer decision.
Only `confirmed_correct` with every identity/evidence field supplied marks
that sample's source identity `verified`; other decisions stay unverified.

For duplicate proposals, use `record_duplicate_approval_in_csv` only after a
review decision has been recorded. These helpers atomically update only the
named Phase 5.5 CSV, preserve the event history, reject duplicate/missing
keys, and never write to dataset files. Use one reviewer/writer at a time;
the CSV workflow is not a multi-user database.

The license registry requires explicit license-specific fields in addition
to a human review event; validate it with `validate_license_record` before
marking it verified. Do not record a permission as `PERMITTED` without
authoritative evidence for the exact source/version and underlying media.

## Current review status

The generated queue and source-provenance registry each have 225,950 pending
sample records. Across the provenance registry, 541 distinct filename
candidates appear and 16 records have no filename candidate. The duplicate
approval registry has 157 pending proposals; the licensing registry has five
unverified candidates with unknown permissions. No human approval was
recorded by this phase. See the
[split approval report](./phase5_5_split_approval_report.md) and
[readiness gate report](./phase5_5_readiness_gate_report.md).
