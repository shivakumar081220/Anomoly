# Phase 5 — Future Event-Classifier Training Plan

**Status:** Planning only — no training, data retrieval, model changes, or
inference changes were performed.

**Readiness:** **NOT READY** pending usable data, verified provenance, and
dataset/model-weight licensing.

## Evidence boundary

### Verified in this audit

- The clean branch already has an optional MC3-18 training and inference path.
  `training/train_event_classifier.py` builds a separate experiment, while
  `backend/services/event_classification_service.py` classifies an
  anomaly-associated clip and returns `unclassified` when weights are missing
  or confidence is below the configured threshold.
- The current inference service runs event classification after the existing
  detector/localization stages and stores it in a separate
  `event_classification` result. The C3D binary scores/threshold are not
  replaced by event labels.
- No event-classifier checkpoint or Kinetics MC3 initialization weights are
  present in this clean worktree. No external dataset cache is present.
- Current local data and license findings are in
  [the readiness report](phase5_dataset_readiness_report.md).

### Recommendations, not implementation

Everything below is a proposed future workflow. It requires a separate
approval after licensing and data readiness are resolved. It does not authorize
downloading datasets/weights, installing dependencies, training, or changing
the application.

## Recommended model approach

1. Keep the existing C3D detector and anomaly threshold as the authoritative
   binary detection path.
2. Treat MC3-18 as a separately versioned, optional event classifier operating
   only on already-local, anomaly-associated intervals.
3. Start with a source-specific classification experiment rather than pooling
   labels whose definitions differ. Preserve labels such as
   `ano_aad::Fighting` and `xd_violence::Fighting` as distinct until a reviewed
   cross-dataset label map exists.
4. Prefer a verified Torchvision Kinetics-400 MC3-18 initialization checkpoint
   if its terms permit the intended use. The checkpoint is not in this checkout.
   Document weight source, version, SHA-256, license and training provenance.
5. The existing model builder creates an MC3-18 head for a supplied class
   count. The current training path is single-label; the original XD-Violence
   has co-occurring labels. A multi-label objective/head would require a
   separately approved training-code change. Do not collapse its labels just
   to fit the existing loss.

## Dataset admission requirements

Do not admit a dataset until all of these are recorded and reviewed:

- **Rights:** exact source/version, license text, allowed training/deployment
  purposes, attribution obligations, redistribution terms, and underlying
  video rights. Resolve conflicts in dataset cards; do not treat a CLI
  acknowledgement flag as permission.
- **Provenance:** source video ID, original source/camera or sequence ID when
  available, source split, download URL/record, byte size, SHA-256 and
  acquisition date. Keep the manifest outside Git and keep raw media outside
  the repository.
- **Labels:** source-native label, label level (video/segment/frame), annotation
  guidelines, timestamps/frame indices and timebase where available, unknown
  or ambiguous cases, and normal/anomaly definitions.
- **Quality:** playable media, duration, resolution, frame rate, codec, decode
  errors, duplicate/near-duplicate findings and missing annotations.
- **Coverage:** enough independent source groups per label to place groups in
  train, validation and test. Three groups per class is only the mathematical
  minimum for nonempty partitions, not a statistically adequate evaluation.
  Determine useful sample sizes from variability/precision needs and report
  all per-class counts.
- **Model input rights:** separately verify the Kinetics MC3-18 initialization
  weight terms. Dataset permission does not automatically clear pretrained
  weights.

## Proposed label taxonomy — do not apply yet

Retain source names and namespaces as the ground-truth labels. A coarse
cross-source ontology can be considered only after domain experts review
definitions and examples.

| Source | Native labels seen in source metadata | Planning notes |
|---|---|---|
| Local UCF-Crime-like frame tree (origin unverified) | Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism, NormalVideos | Do not map until source/version is confirmed. `Arson` is not identical to every fire; Burglary, Robbery, Stealing and Shoplifting have different definitions. |
| ATM Positions | Exiting, Looking_back_left, Looking_back_right, Suspicious, Normal | Pose/behavior labels, not a crime taxonomy. Keep separate from anomaly event classes. |
| Ano-AAD | Arrest, Attack, Burglary, Explosion, Fighting, Ill-treatment, Traffic Irregularities, fire-raising, violence, Normal | Video-level labels in the publisher's folder listing; category definitions and source rights need review. |
| Original XD-Violence | Abuse, Car Accident, Explosion, Fighting, Riot, Shooting; multiple labels may co-occur | Preserve as multi-label if this source is selected. Normal/non-violent examples are separate. |
| XD-Violence Single-Label Edition | Abuse, CarAccident, Explosion, Fighting, Normal, Riot, Shooting | A distinct filtered derivative, not interchangeable with original XD-Violence. Its license is Unknown. |

Tentative coarse concepts for a future, explicitly approved mapping:
`normal/no target event`, `physical violence`, `property crime`,
`fire/explosion`, `traffic accident`, `public disorder`, and
`source-specific/other`. A mapping must define inclusion/exclusion examples
and must not infer “intrusion,” intent, guilt, or a more specific crime than
the annotation supports. An unmapped class stays source-native.

## Data preparation strategy

1. Create a versioned, read-only manifest for a single approved dataset version.
   Include relative path, source group, split hint, label(s), annotation
   provenance, size and SHA-256. Do not store video bytes in SQLite or Git.
2. Verify rights before retrieval. If separately approved, retrieve only to the
   documented external data cache; do not copy it into the repository.
3. Validate media metadata first. Reject corrupt/unreadable files and record
   them; do not silently drop them. Decode only the clip windows required for
   the experiment.
4. Preserve source-specific labels, normal examples and original split
   information. Convert temporal frame boundaries to seconds only with a
   verified frame-rate/timebase.
5. Deduplicate using exact SHA-256. Add perceptual image/video matching and
   source-ID/camera-sequence checks before splitting. Resolve cross-label
   duplicates rather than arbitrarily selecting one label.
6. Produce a dataset report with label counts at the **source-video** level,
   not frame counts alone. Include missing/corrupt data, source groups, class
   balance, annotation type and licensing record.
7. Freeze a split manifest before training. Any change to data, labels,
   preprocessing, or split produces a new experiment identifier.

## Split strategy and leakage controls

- Split by original recording/source ID or camera sequence, never by extracted
  frames. All clips and frames from the same source stay in exactly one split.
- Use exact-hash and perceptual duplicate checks across splits and across
  candidate datasets before training.
- Preserve a dataset's official held-out test partition when available.
  For XD-Violence, keep the official test data entirely untouched; use only
  source-grouped portions of official training data for train/validation.
- For sources without a published split, make a reproducible, stratified
  source-group split (for example 70/15/15 as an initial proposal), using a
  fixed seed. Do not split if each label cannot appear in all intended
  partitions with distinct independent groups.
- If a source video appears in multiple categories or has multiple labels,
  keep its whole group together and use the label format appropriate to that
  source. Do not duplicate its frames across partitions.
- Report the number of source groups per class per split and the hashes,
  group identifiers, and reasons for any exclusions.

## Training configuration proposal

These are cautious starting points aligned with existing repository defaults,
not validated performance settings:

| Setting | Proposal |
|---|---|
| Backbone | Torchvision MC3-18 initialized from an approved Kinetics-400 checkpoint. |
| Clip | 16 uniformly sampled frames from an annotated/localized interval; 112-pixel crop initially. |
| Batch | 1 on a 4 GB GTX 1650; measure actual peak memory before any longer run. |
| Freeze strategy | Train the classification head first; unfreeze at most `layer4` only if validation supports it and memory allows. |
| Optimizer/config | Start from current defaults (`learning_rate=1e-4`, seed 42, up to 20 epochs); use validation early stopping (currently configured patience 5). Tune only on validation groups. |
| Precision/device | CPU-first for data/shape checks. The present PyTorch build is CPU-only despite the visible GTX 1650. Use mixed precision only after installing/validating an approved CUDA-compatible environment. |
| Loss | Cross-entropy for a verified single-label dataset; sigmoid/BCE-style multi-label training for original multi-label XD only after an approved trainer/model change. |
| Checkpoint | New experiment-only checkpoint with model version, label map, source versions, split manifest hash, preprocessing, weight provenance and calibration metadata. Never overwrite C3D/detector weights. |

The GTX 1650 may constrain clip length, batch size, and fine-tuning depth.
CPU-only training may be slow. Do not promise runtime, accuracy or memory
requirements until a short, separately approved measured run on real data.

## Evaluation plan

Evaluate the event classifier independently of the C3D anomaly detector:

1. Lock a video/source-isolated test split before model selection. No frames
   from a test source may enter training or validation.
2. Report source-video counts per class and split, class-wise precision and
   recall, macro F1, confusion matrix for single-label tasks, and exact
   multilabel metrics for multi-label tasks. Include per-class support and
   confidence intervals where feasible; do not report only overall accuracy.
3. Analyze false positives and false negatives by reviewing sampled clips,
   annotation boundaries, difficult subclasses, camera/domain conditions and
   decode quality. Keep uncertain/ambiguous labels explicit.
4. Calibrate confidence on validation data only (for example temperature
   scaling for single-label logits or per-class calibration for multi-label
   outputs). Select the “uncertain” threshold on validation according to a
   documented risk/coverage objective. Never calibrate on the held-out test.
5. Report calibration measures (such as reliability diagrams and ECE/Brier
   score where appropriate) separately from classification metrics.
6. Measure per-clip CPU and GPU latency, preprocessing and total latency,
   peak VRAM/RAM, batch size, frame count/resolution, device/software versions,
   and cold/warm model-loading time. Use the same input pipeline as the
   application.
7. Separately report C3D binary anomaly metrics using its existing threshold
   and labels. Do not combine detector and event-classifier scores into one
   metric or claim that event classification improves anomaly detection without
   a separate controlled evaluation.
8. No evaluation score is available now. Do not create estimated or synthetic
   “real-data” performance metrics.

## Optional integration design

```text
Video
  -> existing C3D feature extraction and binary anomaly scores (unchanged)
  -> existing temporal localization and anomaly intervals (unchanged)
  -> optional MC3-18 classification of interval-aligned clips
  -> event label(s), confidence, model/version status
  -> existing evidence frames and incident report
```

Required behavior for a future approved integration:

- Treat event classification as enrichment only. Never alter the C3D scores,
  threshold, `is_anomaly`, or localized intervals.
- Keep the classifier optional. Missing/invalid weights, missing classes, or
  runtime errors must yield an explicit `unclassified`/unavailable status and
  must not fail the base anomaly result.
- Low or uncalibrated confidence must be presented as **uncertain**, not as a
  verified incident category. Do not call a softmax score a probability unless
  calibrated.
- Attach model version, checkpoint hash, dataset versions, label namespace,
  preprocessing and calibration version to each classification.
- Associate each prediction with the precise interval/clip and timestamp used.
  The current optional service selects the highest-scoring anomaly segment;
  extending this to every interval would be a separately tested API/schema
  change, not part of this audit.
- Preserve original evidence frames and report that the event label is a model
  prediction, not ground truth or proof of intent.

## Risks, approval gates, and next steps

1. **Resolve provenance and legal rights first.** The local frame tree has no
   source/license record. ATM's listed license conflicts with its description;
   Ano-AAD's declared CC BY-NC-SA terms restrict commercial use and underlying
   video rights need checking; XD-Violence's license is unknown.
2. **Obtain usable, authorized media and annotation manifests** only after
   permission is confirmed. The checkout paths are Git LFS pointers; although
   16 small sample-video target objects are cached locally, they are unlabelled
   and are not represented in the trainer's external-cache manifest.
3. **Resolve duplicate and split issues.** Investigate the 666 repeated frame
   payload occurrences, cross-root and cross-label duplicates, incomplete
   class coverage, and missing source IDs before creating splits.
4. **Review MC3 initialization-weight terms and availability.** The documented
   Kinetics checkpoint is not in this worktree; downloading it requires
   separate approval.
5. **Validate the environment** before training. The current Python is 3.10.9
   with CPU-only PyTorch; do not install CUDA/PyTorch or other heavy packages
   without explicit approval.
6. Once all gates pass, propose a small reproducibility/preflight run and
   request explicit training approval. This plan itself does not authorize it.

## Final status

**NOT READY.** There is no usable local video training set, the only local
frame tree is incomplete and has leakage/label-integrity concerns, and all
candidate dataset licensing requires further review. No training was started.
