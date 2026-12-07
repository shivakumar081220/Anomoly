import csv
import json
from pathlib import Path

import pytest

from training.dataset_verification import (
    audit_phase52_artifacts,
    iter_annotation_records,
    validate_annotation_records,
    validate_evidence_registry,
)


MANIFEST_FIELDS = (
    "relative_path",
    "file_type",
    "split",
    "class",
    "label_status",
    "local_payload_available",
    "sha256",
    "lfs_pointer_status",
    "lfs_object_status",
    "source_video_id",
    "source_video_id_candidate",
    "source_video_id_status",
    "annotation_availability",
    "annotation_status",
    "metadata_status",
)
DUPLICATE_FIELDS = (
    "finding_type",
    "duplicate_group_id",
    "relative_path",
    "split_candidate",
    "class_candidate",
    "sha256",
    "lfs_oid",
    "duplicate_count",
    "group_split_candidates",
    "group_class_candidates",
    "evidence_type",
    "confidence",
)


def _evidence(artifact, kind="repository_observation"):
    return [{"artifact": artifact, "locator": "test fixture", "kind": kind}]


def _registry():
    pending = {"decision": "pending", "reviewer": "unknown", "reviewed_at": None}
    return {
        "schema_version": 1,
        "datasets": [
            {
                "dataset_id": "local_candidate",
                "source": {
                    "status": "unverified",
                    "provider": "unknown",
                    "official_source_url": None,
                    "download_reference": "unknown",
                    "evidence": _evidence("docs/source-claim.md", "repository_claim"),
                },
                "license": {
                    "status": "unknown",
                    "verification_status": "unverified",
                    "reported_license": "unknown",
                    "commercial_use": "unknown",
                    "redistribution": "unknown",
                    "attribution": "unknown",
                    "derivative_work": "unknown",
                    "underlying_video_rights": "unknown",
                    "evidence": _evidence("docs/source-claim.md", "repository_claim"),
                },
                "labels": {
                    "status": "unverified",
                    "taxonomy": "unknown",
                    "evidence": [],
                },
                "annotations": {
                    "status": "unknown",
                    "formats": [],
                    "evidence": [],
                },
                "split": {
                    "status": "unverified",
                    "assignment": "unknown",
                    "source_group_status": "unknown",
                    "evidence": [],
                },
                "review": pending,
            }
        ],
    }


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _manifest_row(path, split, label, digest, candidate=""):
    return {
        "relative_path": path,
        "file_type": "image",
        "split": split,
        "class": label,
        "label_status": "unverified",
        "local_payload_available": "True",
        "sha256": digest,
        "lfs_pointer_status": "valid",
        "lfs_object_status": "present_and_hash_verified",
        "source_video_id": "",
        "source_video_id_candidate": candidate,
        "source_video_id_status": "unverified",
        "annotation_availability": "not_detected",
        "annotation_status": "unverified",
        "metadata_status": "ok",
    }


def _duplicate_row(group_id, path, split, label, evidence, digest, oid=""):
    return {
        "finding_type": "exact_content_duplicate",
        "duplicate_group_id": group_id,
        "relative_path": path,
        "split_candidate": split,
        "class_candidate": label,
        "sha256": digest,
        "lfs_oid": oid,
        "duplicate_count": "2",
        "group_split_candidates": "test;train",
        "group_class_candidates": "Fighting;Robbery",
        "evidence_type": evidence,
        "confidence": "confirmed_identifier",
    }


def test_registry_preserves_unknowns_and_repo_claims_as_unverified():
    normalized = validate_evidence_registry(_registry())

    dataset = normalized["datasets"][0]
    assert dataset["source"]["status"] == "unverified"
    assert dataset["license"]["verification_status"] == "unverified"
    assert dataset["license"]["commercial_use"] == "unknown"
    assert dataset["labels"]["taxonomy"] == "unknown"
    assert dataset["review"]["decision"] == "pending"


def test_registry_rejects_verified_source_without_authoritative_review():
    registry = _registry()
    registry["datasets"][0]["source"]["status"] = "verified"

    with pytest.raises(ValueError, match="repository claims alone"):
        validate_evidence_registry(registry)


def test_registry_requires_accepted_named_review_for_verified_evidence():
    registry = _registry()
    dataset = registry["datasets"][0]
    dataset["source"]["status"] = "verified"
    dataset["source"]["evidence"] = _evidence(
        "docs/source-claim.md", "external_authoritative"
    )

    with pytest.raises(ValueError, match="accepted reviewer decision"):
        validate_evidence_registry(registry)


def test_registry_rejects_path_traversal_and_missing_evidence_files(tmp_path):
    registry = _registry()
    registry["datasets"][0]["source"]["evidence"][0]["artifact"] = "../outside.md"

    with pytest.raises(ValueError, match="safe relative path"):
        validate_evidence_registry(registry)

    registry["datasets"][0]["source"]["evidence"][0]["artifact"] = "missing.md"
    with pytest.raises(ValueError, match="existing file"):
        validate_evidence_registry(registry, tmp_path)


def test_manifest_and_duplicate_summary_distinguish_confirmed_and_unverified(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    _write_csv(
        manifest,
        MANIFEST_FIELDS,
        [
            _manifest_row("train/Fighting/a.png", "train", "Fighting", "a" * 64, "scene"),
            _manifest_row("test/Robbery/b.png", "test", "Robbery", "a" * 64, "scene"),
        ],
    )
    _write_csv(
        duplicates,
        DUPLICATE_FIELDS,
        [
            _duplicate_row(
                "sha256:" + "a" * 64,
                "train/Fighting/a.png",
                "train",
                "Fighting",
                "SHA-256 of accessible payload",
                "a" * 64,
            ),
            _duplicate_row(
                "sha256:" + "a" * 64,
                "test/Robbery/b.png",
                "test",
                "Robbery",
                "SHA-256 of accessible payload",
                "a" * 64,
            ),
            _duplicate_row(
                "lfs-oid:" + "b" * 64,
                "train/Fighting/c.png",
                "train",
                "Fighting",
                "LFS OID; payload unavailable for hash verification",
                "",
                "b" * 64,
            ),
        ],
    )

    summary = audit_phase52_artifacts(manifest, duplicates)

    assert summary["manifest"]["media_file_count"] == 2
    assert summary["manifest"]["filename_derived_source_candidate_count"] == 1
    assert summary["manifest"]["verified_source_video_id_count"] == 0
    assert summary["manifest"]["label_status_counts"] == {"unverified": 2}
    assert summary["manifest"]["taxonomy_comparison"]["assessment"] == (
        "not_assessed_without_authoritative_taxonomy"
    )
    assert summary["duplicates"]["sha256_confirmed_duplicate_group_count"] == 1
    assert summary["duplicates"]["repeated_lfs_oid_without_payload_confirmation_group_count"] == 1
    assert summary["duplicates"]["cross_split_exact_identifier_group_count"] == 2
    assert summary["duplicates"]["cross_class_exact_identifier_group_count"] == 2
    assert summary["automatic_training"] is False
    assert summary["automatic_relabeling"] is False


def test_manifest_reports_label_case_inconsistency_and_explicit_taxonomy_diff(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    _write_csv(
        manifest,
        MANIFEST_FIELDS,
        [
            _manifest_row("train/Fighting/a.png", "train", "Fighting", "a" * 64),
            _manifest_row("train/fighting/b.png", "train", "fighting", "b" * 64),
        ],
    )
    _write_csv(duplicates, DUPLICATE_FIELDS, [])

    summary = audit_phase52_artifacts(
        manifest,
        duplicates,
        expected_labels=["Fighting", "Assault"],
    )["manifest"]

    assert summary["directory_label_case_conflicts"] == {
        "fighting": ["Fighting", "fighting"]
    }
    assert summary["taxonomy_comparison"]["missing_expected_labels"] == ["assault"]
    assert summary["taxonomy_comparison"]["unexpected_observed_labels"] == []


def test_empty_manifest_is_reported_without_claiming_readiness(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    _write_csv(manifest, MANIFEST_FIELDS, [])
    _write_csv(duplicates, DUPLICATE_FIELDS, [])

    summary = audit_phase52_artifacts(manifest, duplicates)

    assert summary["manifest"]["manifest_row_count"] == 0
    assert summary["manifest"]["media_file_count"] == 0
    assert summary["duplicates"]["duplicate_group_count"] == 0
    assert summary["automatic_training"] is False


def test_malformed_manifest_path_is_counted_not_used_as_a_label(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    _write_csv(
        manifest,
        MANIFEST_FIELDS,
        [_manifest_row("../outside.png", "train", "Fighting", "a" * 64)],
    )
    _write_csv(duplicates, DUPLICATE_FIELDS, [])

    summary = audit_phase52_artifacts(manifest, duplicates)["manifest"]

    assert summary["unsafe_manifest_path_row_count"] == 1
    assert summary["media_file_count"] == 0


def test_annotation_csv_validation_checks_structure_and_references(tmp_path):
    annotations = tmp_path / "labels.csv"
    annotations.write_text(
        "media_path,event,start,end\n"
        "train/Fighting/a.mp4,fighting,1,2\n"
        "train/Fighting/missing.mp4,,,\n",
        encoding="utf-8",
    )

    records = list(iter_annotation_records(annotations, "csv"))
    result = validate_annotation_records(
        records,
        {"train/Fighting/a.mp4"},
        required_fields=("event", "start", "end"),
    )

    assert result["row_count"] == 2
    assert result["valid_reference_count"] == 1
    assert result["error_count"] == 2
    assert {item["issue"] for item in result["errors"]} == {
        "missing_required_fields",
        "media_reference_not_found",
    }
    assert result["annotation_semantics_verified"] is False


def test_annotation_jsonl_rejects_malformed_and_non_object_rows(tmp_path):
    annotations = tmp_path / "labels.jsonl"
    annotations.write_text('{"media_path":"a.mp4"}\n[\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2 is malformed"):
        list(iter_annotation_records(annotations, "jsonl"))

    annotations.write_text('["not", "an", "object"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must contain an object"):
        list(iter_annotation_records(annotations, "jsonl"))


def test_annotation_references_reject_traversal_and_unsupported_formats(tmp_path):
    result = validate_annotation_records(
        [{"media_path": "..\\outside.mp4", "event": "unknown"}],
        {"train/a.mp4"},
    )
    assert result["errors"][0]["issue"] == "invalid_media_reference"

    with pytest.raises(ValueError, match="Unsupported annotation format"):
        list(iter_annotation_records(tmp_path / "labels.xml", "xml"))


def test_analysis_is_read_only_for_input_artifacts(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    _write_csv(manifest, MANIFEST_FIELDS, [])
    _write_csv(duplicates, DUPLICATE_FIELDS, [])
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(_registry()), encoding="utf-8")
    before = {
        path: path.read_bytes()
        for path in (manifest, duplicates, registry_path)
    }

    validate_evidence_registry(json.loads(registry_path.read_text(encoding="utf-8")))
    audit_phase52_artifacts(manifest, duplicates)

    assert {path: path.read_bytes() for path in before} == before
    assert set(tmp_path.iterdir()) == {manifest, duplicates, registry_path}


def test_invalid_manifest_schema_fails_explicitly(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    manifest.write_text("relative_path,file_type\n", encoding="utf-8")
    _write_csv(duplicates, DUPLICATE_FIELDS, [])

    with pytest.raises(ValueError, match="Manifest CSV is missing columns"):
        audit_phase52_artifacts(manifest, duplicates)
