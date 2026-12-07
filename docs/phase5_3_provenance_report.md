# Phase 5.3 — Dataset Provenance Verification

## Outcome

**Provenance remains unverified.** Phase 5.2's full inventory contains a
local frame collection, but no source/version manifest or acquisition record
that establishes its origin. ATM, Ano-AAD, original XD-Violence, and the
XD-Violence Single-Label Edition were not identified in the audited
`dataset/` root. A recorded URL or repository claim is evidence that a claim
was documented, not proof that the local media came from that source.

The structured registry is [phase5_3_evidence_registry.json](./phase5_3_evidence_registry.json).
It records candidate URLs, providers/download references as unknown where
not evidenced, evidence citations, verification status, and pending reviewer
decisions. No entry is independently verified.

## Evidence boundary

This review used repository records and the full Phase 5.2 inventory only.
No external websites were accessed, no dataset owner was contacted, and no
new data was acquired. The dataset was not modified. Phase 5.2's inventory
and duplicate CSVs were read as streaming inputs by the Phase 5.3 verifier.

Evidence sources:

- [Phase 5.2 full audit report](./phase5_2_full_dataset_audit_report.md),
  Sections 3, 6, and 7: local inventory, split/duplicate findings, and
  missing provenance.
- [Phase 5.2 license evidence matrix](./phase5_2_license_evidence_matrix.md):
  previously recorded dataset/source claims and URLs.
- [Phase 5.2 dataset manifest](./phase5_2_dataset_manifest.csv): 225,952
  path rows; 225,950 are image/video entries.
- [Phase 5.2 duplicate report](./phase5_2_duplicate_and_leakage_report.csv):
  path-level exact-hash/OID findings.

## Candidate registry

| Candidate | Local identification | Provider / download reference | Recorded source reference | Verification |
|---|---|---|---|---|
| Local UCF-Crime-like frame collection | Present; exact source and version not established | Unknown / unknown | UCF project URL is recorded in Phase 5.2; local identity is not proven | Unverified |
| ATM Positions | Not identified in audited local root | Unknown / unknown | Third-party Kaggle reference recorded; no official source established | Unverified |
| Ano-AAD | Not identified in audited local root | Unknown / unknown | Third-party Kaggle reference recorded; no independent source record | Unverified |
| Original XD-Violence | Not identified in audited local root | Unknown / unknown | Project URL recorded in Phase 5.2 | Unverified |
| XD-Violence Single-Label Edition | Not identified in audited local root; treated as a distinct derivative candidate | Unknown / unknown | Third-party Kaggle mirror recorded | Unverified |

These are documentation-based candidate associations, not claims that all
five datasets are present locally. The source URLs and references are
preserved in the registry with their evidence kind marked as a repository
claim. Dataset provider identity, acquisition URL/record, version, date, and
file-to-source mapping remain unknown.

## Local collection findings

- The audited inventory contains 225,934 PNG paths and 16 MP4 paths.
- There are 541 distinct filename-derived frame-series candidates. These
  names are not verified source-video identifiers.
- The manifest contains no verified source-video IDs.
- No local source manifest or acquisition record was found in the Phase 5.2
  inventory.
- The source collection's resemblance to a UCF-Crime-like frame tree does not
  establish identity or version.

Evidence: Phase 5.2 full audit report, Sections 3 and 7; Phase 5.2
license/provenance matrix, local collection row.

## Review tracking

Every registry entry currently has `review.decision: pending`, reviewer
`unknown`, and no review date. Repository claims and directory/file patterns
cannot be promoted to verified provenance automatically. A verified status
in a future registry revision requires authoritative or documented human
evidence plus an accepted, named review; repository claims alone are rejected
by the validator.

## Reproducible verification utility

The read-only verifier can be run in Windows PowerShell from the repository
root:

```powershell
python -m training.dataset_verification `
  --manifest .\docs\phase5_2_dataset_manifest.csv `
  --duplicates .\docs\phase5_2_duplicate_and_leakage_report.csv `
  --registry .\docs\phase5_3_evidence_registry.json `
  --project-root .
```

It streams the Phase 5.2 CSVs, validates registry evidence references, and
prints a JSON summary to standard output. It does not write reports, modify
the registry, inspect external URLs, or alter the dataset. The utility
supports optional comparison against a caller-supplied authoritative label
taxonomy; it does not treat the planning document's proposed taxonomy as
authoritative.

## Human actions required

1. Establish exact source, release/version, acquisition path/date, and
   file-to-source mapping for the local frame collection.
2. Obtain authoritative manifests and source-video IDs before asserting
   source independence.
3. Keep the four absent candidate datasets distinct from the present local
   frame collection unless evidence proves their relationship.
4. Attach source artifacts and a named reviewer decision to each future
   registry update. Do not populate unknown values from filename similarity.
