# Phase 5.2 — License and Provenance Evidence Matrix

## Evidence boundary

This matrix is limited to source references and claims already recorded in
the repository's Phase 5 documentation. No external websites were accessed
and no dataset owner was contacted for this audit. **A recorded URL or license
claim is not independent verification and does not establish rights in
underlying recordings.**

The full local `dataset/` inventory did not identify ATM, Ano-AAD, or
XD-Violence content by manifest or source record. The local frame collection
has UCF-Crime-like directory labels, but its exact source/version is
unverified. These entries cover the candidate sources requested for review;
they are not declarations that those datasets are present or approved.

| Dataset / local identification | Evidence for source identification in existing repository | Source URL recorded in repository | License statement recorded | Independent verification | Underlying video rights | Attribution | Commercial-use restrictions | Derivative-work restrictions | Redistribution restrictions | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| Local UCF-Crime-like frame collection; exact origin/version not established | Directory names and prior reports are structurally similar; no source/version manifest proves identity | UCF-Crime project page: https://www.crcv.ucf.edu/projects/real-world/ | No applicable license found in the repository's recorded review | No; local source/version has no manifest | Unclear | Research citation is requested in the recorded source review; this is not a license grant | Unknown | Derivative-model and model-weight rights are not established | Unknown | `unverified` |
| ATM Positions (candidate only; not identified in local tree) | Prior Phase 5 notes link a Kaggle card; no local media or authoritative source record | No official source URL established. Repository records a third-party Kaggle page: https://www.kaggle.com/datasets/ashlinfurtado/atm-positions | Kaggle metadata reportedly says MIT while the description reportedly says CC BY 4.0 | No; conflicting claims and source rights are unresolved | Unclear | Both recorded claims carry attribution obligations, but applicability is unresolved | Unresolved because the declarations conflict and underlying rights are unclear | Not established | Redistribution scope and applicable license remain unresolved | `unverified` |
| Ano-AAD (candidate only; not identified in local tree) | Prior Phase 5 notes link a Kaggle card; no local media or independent source record | No independent official source URL established. Repository records: https://www.kaggle.com/datasets/sayantanroy10121999/anomalous-action-detection-dataset | Kaggle page reportedly declares CC BY-NC-SA 4.0 | No; the declaration and underlying video rights are not independently verified | Unclear, including social/web video rights | Attribution and share-alike obligations are claimed; exact application requires review | Noncommercial restriction applies **if** the recorded declaration governs the relevant material | Share-alike/derivative scope and treatment of derivative model weights remain unresolved | Redistribution scope remains unresolved | `restricted` |
| XD-Violence, original dataset (candidate only; not identified in local tree) | Prior Phase 5 notes record the official project page; no local media or source manifest | Official project page recorded: https://roc-ng.github.io/XD-Violence/ | No explicit license located in the recorded review | No | Unclear | Research citation is requested; citation alone does not grant use rights | Unknown | Not established | Commercial-use and redistribution grants are not established | `unverified` |
| XD-Violence Single-Label Edition (separate derivative/mirror; not identified in local tree) | Prior Phase 5 notes identify a Kaggle mirror; no local media or verified derivative provenance | Repository records a Kaggle mirror: https://www.kaggle.com/datasets/bypktt/xd-violence | Kaggle card reportedly says `Unknown` | No | Unclear | Original research citation is referenced; applicable attribution terms are unknown | Unknown | Derivative terms are unknown; this mirror is not interchangeable with the original multi-label dataset | Redistribution terms are unknown | `unverified` |

## Verified facts versus claims

### Verified from the local audit

- No source manifest or provenance record was found inside the audited
  `dataset/` root.
- The dataset tree contains 225,934 PNG paths and 16 MP4 paths, plus two
  extensionless files. File layout alone does not identify a source.
- No license was independently verified during Phase 5.2.
- No rights statement in this matrix is being applied to the underlying
  recordings as a verified grant.

### Existing repository claims, not independently verified

- The local frame tree resembles a UCF-Crime-like collection.
- ATM's repository-cited Kaggle page has conflicting MIT and CC BY 4.0
  statements.
- Ano-AAD's repository-cited Kaggle page declares CC BY-NC-SA 4.0.
- XD-Violence's recorded project page requests citation but the review found
  no explicit license statement.
- The XD-Violence single-label mirror is recorded as having an `Unknown`
  license.

### Unresolved legal questions

For each dataset actually intended for use, a human/legal review must
establish:

1. Exact source, version, acquisition provenance, and authoritative license.
2. Whether the license applies to every underlying video and any separately
   sourced components.
3. Whether the intended research, commercial, deployment, and model-training
   uses are permitted.
4. Attribution, share-alike, derivative-work, model-weight, and redistribution
   obligations.
5. Whether generated checkpoints or other derivatives may be retained or
   distributed.

Until these questions are resolved with authoritative evidence, none of the
listed candidates is approved for training. `Ano-AAD: restricted` records
the repository's claimed noncommercial terms; it is **not** permission to use
the dataset.
