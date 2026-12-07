# Phase 5.3 — License Verification

## Outcome

**No candidate dataset's rights are verified for training.** This review
transcribed existing repository evidence only. No external source or
underlying recording rights were checked. A dataset-card statement, citation
request, filename, or repository summary is not a license grant for the
underlying videos.

The evidence registry separates the reported license claim from its
verification status, commercial-use permission, redistribution permission,
attribution, derivative-work terms, and underlying-video rights:
[phase5_3_evidence_registry.json](./phase5_3_evidence_registry.json).

## Evidence matrix

| Dataset candidate | Existing repository claim | Commercial use | Redistribution | Attribution / derivatives | Underlying video rights | Verification / decision |
|---|---|---|---|---|---|---|
| Local UCF-Crime-like frame collection | No applicable license found in the recorded review | Unknown | Unknown | Research citation reportedly requested; derivative terms unknown | Unclear | Unverified; not approved |
| ATM Positions | Kaggle metadata reportedly says MIT while the description reportedly says CC BY 4.0 | Unknown; claims conflict | Unknown | Attribution obligations reported but applicability unresolved | Unclear | Unverified; not approved |
| Ano-AAD | Kaggle page reportedly declares CC BY-NC-SA 4.0 | A noncommercial restriction is claimed if applicable; actual permission unresolved | Unknown | Attribution/share-alike and derivative scope unresolved | Unclear | Restricted claim, independently unverified; not approved |
| Original XD-Violence | No explicit license located in the prior repository review; research citation reportedly requested | Unknown | Unknown | Citation is not a license; derivatives unknown | Unclear | Unverified; not approved |
| XD-Violence Single-Label Edition | Kaggle card reportedly says `Unknown` | Unknown | Unknown | Derivative and attribution terms unknown | Unclear | Unknown/unverified; not approved |

Evidence for each row: [Phase 5.2 license evidence matrix](./phase5_2_license_evidence_matrix.md),
corresponding dataset row. These are repository-recorded claims; they were not
independently verified in this phase.

## Interpretation and limitations

- `Ano-AAD: restricted` records the repository's reported noncommercial
  license claim. The claim is not verified, does not establish that it covers
  underlying recordings, and does not authorize any use.
- ATM's two reported license declarations conflict. Neither is selected as
  the applicable grant.
- A reported citation request for UCF-Crime or XD-Violence does not establish
  commercial, derivative, redistribution, or model-training rights.
- The XD-Violence Single-Label Edition is a separate derivative/mirror
  candidate. Its rights cannot be inferred from the original dataset.
- The local frame collection's exact source is unverified, so no candidate
  license can be assigned to it.
- The Phase 5.2 audit did not identify ATM, Ano-AAD, or either XD-Violence
  candidate inside the audited local root.

## Required legal/evidence review

Before any intended use, a human reviewer must obtain authoritative evidence
for the exact source and version and resolve:

1. The license governing each underlying video and any separately sourced
   content.
2. Whether the intended research, training, commercial, and deployment uses
   are allowed.
3. Attribution, share-alike, derivative-work, model-weight, and
   redistribution obligations.
4. Rights for any later distribution of checkpoints, derived annotations, or
   examples.
5. Any conflicts between dataset-card metadata, descriptions, source terms,
   and video-owner rights.

Until then, usage permission is **unknown** and training remains NO-GO.

Evidence baseline: [Phase 5.2 readiness decision](./phase5_2_readiness_decision.md).
