import csv
import hashlib
import json
from pathlib import Path

import pytest

from training.dataset_approval import (
    CORRECTION_ACTIONS,
    MANIFEST_REQUIRED_FIELDS,
    approve_duplicate_action,
    append_review_event,
    build_split_proposal,
    current_readiness_evidence,
    evaluate_training_readiness,
    generate_approval_registries,
    license_permits_use,
    READINESS_CONDITIONS,
    record_duplicate_approval_in_csv,
    record_provenance_identity_in_csv,
    record_review_in_csv,
    reject_duplicate_action,
    validate_duplicate_approval_record,
    validate_license_record,
    validate_provenance_record,
)


def _write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _manifest_row(path, split, label, file_type="image", candidate="frame001", available="True"):
    row = {field: "" for field in MANIFEST_REQUIRED_FIELDS}
    row.update(
        {
            "relative_path": path,
            "file_type": file_type,
            "split": split,
            "class": label,
            "label_status": "unverified",
            "source_video_id": "",
            "source_video_id_candidate": candidate,
            "source_video_id_status": "unverified",
            "source_status": "unverified",
            "local_payload_available": available,
            "lfs_object_status": (
                "present_and_hash_verified" if available == "True" else "missing"
            ),
        }
    )
    return row


def _correction_row(path, group_id, split_roots, labels, identifier_type="sha256"):
    return {
        "relative_path": path,
        "duplicate_group_id": group_id,
        "identifier_type": identifier_type,
        "identifier": "a" * 64,
        "duplicate_group_size": "2",
        "group_split_candidates": split_roots,
        "group_class_candidates": labels,
        "proposed_action": "human_review_exact_duplicate_across_split_candidates",
        "change_authorized": "false",
        "evidence_source": "docs/phase5_2_duplicate_and_leakage_report.csv",
    }


def _fixture_files(tmp_path):
    manifest = tmp_path / "manifest.csv"
    corrections = tmp_path / "corrections.csv"
    registry = tmp_path / "evidence_registry.json"
    rows = [
        _manifest_row("train/Fighting/a.png", "train", "Fighting", candidate="A001"),
        _manifest_row("test/Robbery/b.png", "test", "Robbery", candidate="B001"),
        _manifest_row(
            "train/Arrest/c.png", "train", "Arrest", candidate="C001", available="False"
        ),
        _manifest_row(
            "train/Arrest/d.png", "train", "Arrest", candidate="C001", available="False"
        ),
        _manifest_row(
            "test videos/T001.mp4", "", "", file_type="video", candidate="", available="True"
        ),
        _manifest_row("train/Fighting/unique.png", "train", "Fighting", candidate="U001"),
    ]
    _write_csv(manifest, sorted(MANIFEST_REQUIRED_FIELDS), rows)
    correction_rows = [
        _correction_row(
            "train/Fighting/a.png",
            "sha256:group-one",
            "test;train",
            "Fighting;Robbery",
        ),
        _correction_row(
            "test/Robbery/b.png",
            "sha256:group-one",
            "test;train",
            "Fighting;Robbery",
        ),
        _correction_row(
            "train/Arrest/c.png",
            "oid:group-two",
            "train",
            "Arrest",
            identifier_type="lfs_oid_unverified",
        ),
        _correction_row(
            "train/Arrest/d.png",
            "oid:group-two",
            "train",
            "Arrest",
            identifier_type="lfs_oid_unverified",
        ),
    ]
    _write_csv(corrections, sorted(correction_rows[0]), correction_rows)
    registry.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": "local-candidate",
                        "dataset_name": "Local candidate; source unverified",
                        "source": {
                            "official_source_url": None,
                            "recorded_candidate_reference_urls": [],
                        },
                        "license": {
                            "reported_license": "No applicable license found",
                            "attribution": "unknown",
                            "derivative_work": "unknown",
                            "underlying_video_rights": "unclear",
                            "claim_notes": "No independent verification.",
                            "evidence": [
                                {
                                    "artifact": "docs/phase5_2_license_evidence_matrix.md",
                                    "locator": "local candidate row",
                                }
                            ],
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return manifest, corrections, registry


def _verified_records():
    return [
        {
            "relative_path": "frames/frame-{:03d}.png".format(index),
            "source_namespace": "corpus-a",
            "source_video_id": "recording-{:03d}".format(index),
            "source_video_id_status": "verified",
            "source_evidence": "reviewed source manifest",
            "label": "Fighting",
            "label_status": "verified",
            "label_evidence": "reviewed annotation guide",
        }
        for index in range(120)
    ]


def test_generated_review_records_are_pending_and_prioritized(tmp_path):
    manifest, corrections, registry = _fixture_files(tmp_path)
    output_dir = tmp_path / "reports"

    summary = generate_approval_registries(manifest, corrections, registry, output_dir)

    assert summary["media_review_records"] == 6
    assert summary["priority_counts"] == {
        "cross_class_duplicate": 2,
        "train_test_exact_hash_overlap": 0,
        "unavailable_or_unverifiable_payload": 2,
        "ambiguous_or_missing_label": 1,
        "routine_validation": 1,
    }
    assert summary["automatically_detected_risk_counts"]["train_test_exact_hash_overlap"] == 2
    assert summary["duplicate_approval_records"] == 4
    assert summary["source_provenance_review_records"] == 6
    assert summary["distinct_filename_candidates"] == 4
    assert summary["samples_without_filename_candidate"] == 1
    assert summary["all_review_decisions_pending"] is True
    assert summary["all_correction_approvals_pending"] is True
    assert summary["source_data_modified"] is False
    assert summary["readiness_decision"] == "NO-GO"

    with (output_dir / "phase5_5_prioritized_review_queue.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        queue = list(csv.DictReader(file_obj))
    assert {row["review_decision"] for row in queue} == {"pending"}
    assert {row["approval_status"] for row in queue} == {"pending"}
    assert {row["human_approved_correction"] for row in queue} == {"false"}
    overlap = next(row for row in queue if row["relative_path"] == "train/Fighting/a.png")
    assert overlap["review_category"] == "cross_class_duplicate"
    assert "train_test_exact_hash_overlap" in overlap["risk_categories"]
    assert overlap["detected_risk_status"] == "automatically_detected"
    assert overlap["human_reviewed_evidence_status"] == "not_reviewed"

    with (output_dir / "phase5_5_source_provenance_review.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        provenance = list(csv.DictReader(file_obj))
    assert all(row["review_decision"] == "pending" for row in provenance)
    assert all(row["verification_status"] == "unverified" for row in provenance)
    candidates = [row for row in provenance if row["filename_video_candidate"] == "C001"]
    assert len(candidates) == 2
    assert {row["relative_path"] for row in candidates} == {
        "train/Arrest/c.png",
        "train/Arrest/d.png",
    }
    assert all(row["original_video_identifier"] == "" for row in candidates)

    with (output_dir / "phase5_5_license_verification_registry.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        licenses = list(csv.DictReader(file_obj))
    assert len(licenses) == 1
    assert licenses[0]["license_name"] == ""
    assert licenses[0]["commercial_use_permission"] == "UNKNOWN"
    assert licenses[0]["research_use_permission"] == "UNKNOWN"
    assert licenses[0]["redistribution_permission"] == "UNKNOWN"
    assert licenses[0]["review_decision"] == "pending"

    with (output_dir / "phase5_5_duplicate_approval_registry.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        duplicates = list(csv.DictReader(file_obj))
    assert len(duplicates) == 4
    assert {row["review_decision"] for row in duplicates} == {"pending"}
    assert {row["approval_status"] for row in duplicates} == {"pending"}
    assert {row["approved_action"] for row in duplicates} == {""}
    assert {row["change_authorized"] for row in duplicates} == {"false"}


def test_invalid_review_decisions_are_rejected():
    with pytest.raises(ValueError, match="Invalid review decision"):
        append_review_event(
            {"approval_status": "pending"},
            "approve",
            "reviewer",
            "annotator",
            "2025-01-01T10:00:00Z",
            "evidence.md",
        )


def test_review_events_preserve_history_and_do_not_approve_corrections():
    original = {
        "review_decision": "pending",
        "approval_status": "pending",
        "review_history_json": json.dumps([{"event_type": "created", "source": "fixture"}]),
    }

    reviewed = append_review_event(
        original,
        "confirmed_incorrect",
        "reviewer-1",
        "label-reviewer",
        "2025-01-01T10:00:00Z",
        "annotation-guide.pdf#page=3",
        "Observed disagreement with authoritative guide.",
    )

    history = json.loads(reviewed["review_history_json"])
    assert history[0] == {"event_type": "created", "source": "fixture"}
    assert history[1]["decision"] == "confirmed_incorrect"
    assert reviewed["review_decision"] == "confirmed_incorrect"
    assert reviewed["approval_status"] == "pending"
    assert original["review_decision"] == "pending"
    assert original["review_history_json"] == json.dumps(
        [{"event_type": "created", "source": "fixture"}]
    )


def test_review_and_duplicate_approval_csv_updates_preserve_audit_history(tmp_path):
    manifest, corrections, registry = _fixture_files(tmp_path)
    output_dir = tmp_path / "reports"
    generate_approval_registries(manifest, corrections, registry, output_dir)
    queue_path = output_dir / "phase5_5_prioritized_review_queue.csv"
    with queue_path.open(encoding="utf-8", newline="") as file_obj:
        queue_rows = list(csv.DictReader(file_obj))
    target = queue_rows[0]
    original_history = target["review_history_json"]

    updated = record_review_in_csv(
        queue_path,
        "review_id",
        target["review_id"],
        "confirmed_correct",
        "reviewer-1",
        "annotator",
        "2025-01-01T10:00:00Z",
        "source-record.md#sample=1",
        "Evidence reviewed.",
    )
    assert updated["review_decision"] == "confirmed_correct"
    assert updated["approval_status"] == "pending"
    assert len(json.loads(updated["review_history_json"])) == 1
    assert original_history == "[]"

    provenance_path = output_dir / "phase5_5_source_provenance_review.csv"
    with provenance_path.open(encoding="utf-8", newline="") as file_obj:
        provenance_rows = list(csv.DictReader(file_obj))
    provenance_id = provenance_rows[0]["provenance_review_id"]
    before_invalid_provenance_review = provenance_path.read_bytes()
    with pytest.raises(ValueError, match="Confirmed source identity requires"):
        record_provenance_identity_in_csv(
            provenance_path,
            provenance_id,
            "confirmed_correct",
            "reviewer-1",
            "provenance-reviewer",
            "2025-01-01T10:00:00Z",
            "source-manifest.md#mapping=pending",
        )
    assert provenance_path.read_bytes() == before_invalid_provenance_review
    provenance = record_provenance_identity_in_csv(
        provenance_path,
        provenance_id,
        "confirmed_correct",
        "reviewer-1",
        "provenance-reviewer",
        "2025-01-01T10:00:00Z",
        "source-manifest.md#mapping=verified",
        original_video_identifier="video-001",
        verified_dataset_namespace="dataset-release-1",
        original_source_filename="camera01/video-001.mp4",
        source_documentation="source-manifest.csv#video-001",
    )
    assert provenance["review_decision"] == "confirmed_correct"
    assert provenance["verification_status"] == "verified"
    assert validate_provenance_record(provenance) is True

    duplicate_path = output_dir / "phase5_5_duplicate_approval_registry.csv"
    with duplicate_path.open(encoding="utf-8", newline="") as file_obj:
        duplicate_rows = list(csv.DictReader(file_obj))
    duplicate = duplicate_rows[0]
    record_review_in_csv(
        duplicate_path,
        "correction_id",
        duplicate["correction_id"],
        "confirmed_correct",
        "reviewer-1",
        "adjudicator",
        "2025-01-01T10:00:00Z",
        "source-record.md#sample=1",
    )
    approved = record_duplicate_approval_in_csv(
        duplicate_path,
        duplicate["correction_id"],
        "approved",
        "reviewer-2",
        "data-owner",
        "2025-01-02T10:00:00Z",
        "approval-record.md#decision=keep",
        action="keep_sample",
    )
    assert approved["approval_status"] == "approved"
    assert approved["approved_action"] == "keep_sample"
    assert approved["change_authorized"] == "false"
    assert [event["event_type"] for event in json.loads(approved["review_history_json"])] == [
        "review",
        "correction_approval",
    ]


@pytest.mark.parametrize(
    "timestamp",
    ["", "2025-01-01T10:00:00", "not-a-date"],
)
def test_review_events_require_valid_timezone_aware_timestamp(timestamp):
    with pytest.raises(ValueError):
        append_review_event(
            {},
            "confirmed_correct",
            "reviewer",
            "annotator",
            timestamp,
            "evidence.md",
        )


def test_duplicate_approval_requires_review_action_and_authorization_evidence():
    pending = {
        "review_decision": "pending",
        "approval_status": "pending",
        "change_authorized": "false",
        "review_history_json": "[]",
    }
    with pytest.raises(ValueError, match="completed human review"):
        approve_duplicate_action(
            pending,
            "keep_sample",
            "reviewer",
            "adjudicator",
            "2025-01-01T10:00:00Z",
            "authorization.md",
        )
    reviewed = append_review_event(
        pending,
        "confirmed_correct",
        "reviewer",
        "adjudicator",
        "2025-01-01T10:00:00Z",
        "source-manifest.csv#row=8",
    )
    with pytest.raises(ValueError, match="Invalid correction action"):
        approve_duplicate_action(
            reviewed,
            "delete_now",
            "reviewer",
            "adjudicator",
            "2025-01-01T10:00:00Z",
            "authorization.md",
        )
    with pytest.raises(ValueError, match="Approval evidence"):
        approve_duplicate_action(
            reviewed,
            "keep_sample",
            "reviewer",
            "adjudicator",
            "2025-01-01T10:00:00Z",
            "",
        )
    approved = approve_duplicate_action(
        reviewed,
        "keep_sample",
        "reviewer",
        "adjudicator",
        "2025-01-01T10:00:00Z",
        "approval-record.md#approval-4",
    )
    validate_duplicate_approval_record(approved)
    assert approved["approval_status"] == "approved"
    assert approved["approved_action"] == "keep_sample"
    assert len(json.loads(approved["review_history_json"])) == 2
    assert approved["change_authorized"] == "false"
    assert CORRECTION_ACTIONS == {
        "keep_sample",
        "remove_duplicate_pending_authorization",
        "correct_label_pending_authorization",
        "move_split_pending_authorization",
        "needs_manual_review",
    }


def test_duplicate_proposal_can_be_rejected_with_auditable_evidence():
    pending = {
        "review_decision": "pending",
        "approval_status": "pending",
        "review_history_json": "[]",
    }
    reviewed = append_review_event(
        pending,
        "confirmed_correct",
        "reviewer",
        "adjudicator",
        "2025-01-01T10:00:00Z",
        "source-manifest.csv#row=8",
    )
    rejected = reject_duplicate_action(
        reviewed,
        "reviewer-2",
        "data-owner",
        "2025-01-02T10:00:00Z",
        "adjudication.md#decision=reject",
    )

    validate_duplicate_approval_record(rejected)
    history = json.loads(rejected["review_history_json"])
    assert rejected["approval_status"] == "rejected"
    assert rejected["approved_action"] == ""
    assert rejected["approval_reviewer_id"] == "reviewer-2"
    assert history[-1]["event_type"] == "correction_rejection"


def test_duplicate_approval_validation_rejects_success_shaped_incomplete_record():
    with pytest.raises(ValueError, match="require human review and evidence"):
        validate_duplicate_approval_record(
            {
                "approval_status": "approved",
                "approved_action": "keep_sample",
                "review_decision": "confirmed_correct",
                "approval_reviewer_id": "reviewer",
                "approval_reviewer_role": "reviewer",
                "approval_timestamp": "2025-01-01T10:00:00Z",
            }
        )
    with pytest.raises(ValueError, match="pending correction cannot contain"):
        validate_duplicate_approval_record(
            {
                "approval_status": "pending",
                "approved_action": "keep_sample",
                "review_decision": "pending",
            }
        )


def test_unknown_license_permissions_block_verification_and_intended_use():
    license_record = {
        "license_name": "",
        "license_evidence_location": "license.md",
        "commercial_use_permission": "UNKNOWN",
        "research_use_permission": "UNKNOWN",
        "redistribution_permission": "UNKNOWN",
        "verification_status": "unverified",
    }
    assert validate_license_record(license_record) is False
    assert license_permits_use(license_record, "research") is False

    license_record["research_use_permission"] = "MAYBE"
    with pytest.raises(ValueError, match="PERMITTED, PROHIBITED, or UNKNOWN"):
        validate_license_record(license_record)


def test_verified_license_requires_evidence_review_and_explicit_permissions():
    license_record = {
        "license_name": "Evidence-backed license",
        "license_evidence_location": "license.txt#section=2",
        "commercial_use_permission": "PROHIBITED",
        "research_use_permission": "PERMITTED",
        "redistribution_permission": "PROHIBITED",
        "verification_status": "verified",
        "review_decision": "confirmed_correct",
        "reviewer_id": "reviewer-2",
        "review_timestamp": "2025-01-01T10:00:00Z",
        "review_evidence_reference": "license-review.md#decision=verified",
        "approval_status": "approved",
        "approval_reviewer_id": "data-owner",
        "approval_reviewer_role": "license-approver",
        "approval_timestamp": "2025-01-02T10:00:00Z",
        "approval_evidence_reference": "approval.md#decision=approve",
    }
    assert validate_license_record(license_record) is True
    assert license_permits_use(license_record, "research") is True
    assert license_permits_use(license_record, "commercial") is False


def test_unverified_source_ids_block_split_and_do_not_create_assignments():
    record = _verified_records()[0]
    record["source_video_id_status"] = "unverified"

    result = build_split_proposal([record], duplicate_groups=[])

    assert result["status"] == "BLOCKED"
    assert result["assignments"] == {}
    assert result["source_group_count"] == 0
    assert "verified source-video ID" in result["blockers"][0]


def test_split_proposal_is_deterministic_and_groups_duplicate_sources():
    records = _verified_records()

    first = build_split_proposal(records, duplicate_groups=[])
    second = build_split_proposal(reversed(records), duplicate_groups=[])

    assert first["status"] == "PROPOSED_PENDING_REVIEW"
    assert first["assignments"] == second["assignments"]
    assert first["sample_counts_by_split"] == second["sample_counts_by_split"]
    assert first["duplicate_leakage_check"]["status"] == "PASS"
    assert first["approval_status"] == "pending"


def test_split_proposal_blocks_cross_split_duplicate_hash_group():
    records = _verified_records()
    initial = build_split_proposal(records, duplicate_groups=[])
    by_split = {}
    for path, split in initial["assignments"].items():
        by_split.setdefault(split, path)
    duplicate_group = {
        "group_id": "sha256:overlap",
        "relative_paths": [by_split["train"], by_split["test"]],
    }

    result = build_split_proposal(records, [duplicate_group])

    assert result["status"] == "BLOCKED"
    assert result["assignments"] == {}
    assert result["duplicate_leakage_check"]["status"] == "FAIL"


def test_split_proposal_requires_complete_duplicate_group_evidence():
    result = build_split_proposal(_verified_records())

    assert result["status"] == "BLOCKED"
    assert result["assignments"] == {}
    assert result["duplicate_leakage_check"]["status"] == "BLOCKED"
    assert "duplicate-group evidence" in result["blockers"][0]


def test_readiness_gate_fails_closed_for_missing_payloads_labels_and_approvals():
    evidence = current_readiness_evidence()
    evidence["license"]["passed"] = True
    evidence["payloads"]["passed"] = False
    evidence["labels"]["passed"] = False

    result = evaluate_training_readiness(evidence)

    assert result["decision"] == "NO-GO"
    assert all(check["status"] in {"PASS", "FAIL"} for check in result["checks"])
    failed = {check["condition"] for check in result["checks"] if check["status"] == "FAIL"}
    assert {"payloads", "labels", "split_approval", "approval_evidence"}.issubset(failed)


def test_readiness_go_requires_all_conditions_and_evidence():
    evidence = {
        name: {"passed": True, "evidence_references": ["approved-evidence.md"]}
        for name, _ in READINESS_CONDITIONS
    }

    result = evaluate_training_readiness(evidence)

    assert result["decision"] == "GO"
    assert all(check["status"] == "PASS" for check in result["checks"])
    assert result["blockers"] == []


def test_readiness_requires_evidence_references_even_if_condition_is_true():
    evidence = {
        name: {"passed": True, "evidence_references": ["reviewed-evidence.md"]}
        for name, _ in READINESS_CONDITIONS
    }
    evidence["license"]["evidence_references"] = []

    result = evaluate_training_readiness(evidence)

    assert result["decision"] == "NO-GO"
    assert result["checks"][0]["status"] == "FAIL"


def test_registry_generation_refuses_overwrite_and_protected_dataset_root(tmp_path):
    manifest, corrections, registry = _fixture_files(tmp_path)
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    existing = output_dir / "phase5_5_prioritized_review_queue.csv"
    existing.write_text("keep\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        generate_approval_registries(manifest, corrections, registry, output_dir)
    assert existing.read_text(encoding="utf-8") == "keep\n"

    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    with pytest.raises(ValueError, match="outside the dataset root"):
        generate_approval_registries(
            manifest,
            corrections,
            registry,
            dataset_root / "reports",
            protected_roots=[dataset_root],
        )
    assert list(dataset_root.iterdir()) == []


def test_unauthorized_correction_proposals_never_modify_source_files(tmp_path):
    manifest, corrections, registry = _fixture_files(tmp_path)
    inputs_before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (manifest, corrections, registry)
    }
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    protected_file = dataset_root / "sample.png"
    protected_file.write_bytes(b"untouched fixture")
    protected_hash = hashlib.sha256(protected_file.read_bytes()).hexdigest()

    summary = generate_approval_registries(
        manifest,
        corrections,
        registry,
        tmp_path / "reports",
        protected_roots=[dataset_root],
    )

    assert summary["source_data_modified"] is False
    assert all(
        hashlib.sha256(path.read_bytes()).hexdigest() == digest
        for path, digest in inputs_before.items()
    )
    assert hashlib.sha256(protected_file.read_bytes()).hexdigest() == protected_hash


def test_registry_generation_rejects_authorized_phase54_correction(tmp_path):
    manifest, corrections, registry = _fixture_files(tmp_path)
    with corrections.open(encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    rows[0]["change_authorized"] = "true"
    _write_csv(corrections, rows[0].keys(), rows)

    with pytest.raises(ValueError, match="unexpectedly authorized"):
        generate_approval_registries(
            manifest, corrections, registry, tmp_path / "reports"
        )
    assert not (tmp_path / "reports").exists()
