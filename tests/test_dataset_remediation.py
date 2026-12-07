import csv
from pathlib import Path

import pytest

from training.dataset_remediation import (
    CORRECTION_FIELDS,
    DUPLICATE_REQUIRED_FIELDS,
    LABEL_REVIEW_FIELDS,
    MANIFEST_REQUIRED_FIELDS,
    generate_review_manifests,
    propose_deterministic_group_splits,
)


def _write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _manifest_row(path, split, label, file_type="image", label_status="unverified"):
    return {
        "relative_path": path,
        "file_type": file_type,
        "split": split,
        "class": label,
        "label_status": label_status,
        "source_status": "unverified",
        "source_video_id": "",
        "source_video_id_candidate": "source_candidate",
        "source_video_id_status": "unverified",
        "annotation_status": "unverified",
        "annotation_availability": "not_detected",
        "sha256": "a" * 64,
        "lfs_oid": "a" * 64,
        "lfs_object_status": "present_and_hash_verified",
        "local_payload_available": "True",
    }


def _duplicate_row(
    group_id,
    path,
    split,
    label,
    group_splits,
    group_classes,
    evidence="SHA-256 of accessible payload",
    digest="a" * 64,
    oid="a" * 64,
    group_size=2,
):
    return {
        "finding_type": "exact_content_duplicate",
        "duplicate_group_id": group_id,
        "relative_path": path,
        "split_candidate": split,
        "class_candidate": label,
        "file_type": "image",
        "file_size_bytes": "128",
        "sha256": digest,
        "lfs_oid": oid,
        "duplicate_count": str(group_size),
        "group_split_candidates": group_splits,
        "group_class_candidates": group_classes,
        "evidence_type": evidence,
        "confidence": "confirmed_identifier",
        "notes": "synthetic fixture",
    }


def _fixtures(tmp_path):
    manifest = tmp_path / "manifest.csv"
    duplicates = tmp_path / "duplicates.csv"
    rows = [
        _manifest_row("train/Fighting/a.png", "train", "Fighting"),
        _manifest_row("test/Robbery/b.png", "test", "Robbery"),
        _manifest_row("train/Arrest/c.png", "train", "Arrest"),
        _manifest_row("test videos/T001.mp4", "", "", "video"),
        _manifest_row("train/Fighting/unique.png", "train", "Fighting"),
    ]
    duplicate_rows = [
        _duplicate_row(
            "sha256:" + "a" * 64,
            "train/Fighting/a.png",
            "train",
            "Fighting",
            "test;train",
            "Fighting;Robbery",
        ),
        _duplicate_row(
            "sha256:" + "a" * 64,
            "test/Robbery/b.png",
            "test",
            "Robbery",
            "test;train",
            "Fighting;Robbery",
        ),
        _duplicate_row(
            "sha256:" + "b" * 64,
            "train/Arrest/c.png",
            "train",
            "Arrest",
            "train",
            "Arrest",
            "LFS OID; payload unavailable for hash verification",
            "",
            "b" * 64,
            2,
        ),
        _duplicate_row(
            "sha256:" + "b" * 64,
            "train/Arrest/d.png",
            "train",
            "Arrest",
            "train",
            "Arrest",
            "LFS OID; payload unavailable for hash verification",
            "",
            "b" * 64,
            2,
        ),
    ]
    rows.append(_manifest_row("train/Arrest/d.png", "train", "Arrest"))
    _write_csv(manifest, sorted(MANIFEST_REQUIRED_FIELDS), rows)
    _write_csv(duplicates, sorted(DUPLICATE_REQUIRED_FIELDS), duplicate_rows)
    return manifest, duplicates


def test_generates_sample_level_proposals_without_source_changes(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)
    manifest_before = manifest.read_bytes()
    duplicates_before = duplicates.read_bytes()
    output_dir = tmp_path / "reports"

    summary = generate_review_manifests(manifest, duplicates, output_dir)

    assert summary["media_paths_in_label_review_manifest"] == 6
    assert summary["cross_class_review_paths"] == 2
    assert summary["cross_split_review_paths"] == 2
    assert summary["correction_manifest_rows"] == 4
    assert summary["all_proposals_only"] is True
    assert summary["source_data_modified"] is False
    assert manifest.read_bytes() == manifest_before
    assert duplicates.read_bytes() == duplicates_before

    with (output_dir / "phase5_4_label_review_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        label_rows = list(csv.DictReader(file_obj))
    assert len(label_rows) == 6
    target = next(row for row in label_rows if row["relative_path"] == "train/Fighting/a.png")
    assert target["review_priority"] == (
        "dataset_wide_label_verification|urgent_cross_class_label_review|"
        "urgent_split_and_label_review"
    )
    assert target["proposed_label"] == "unknown"
    assert target["proposed_split"] == "unassigned_pending_source_verification"
    assert target["review_decision"] == "pending"

    with (output_dir / "phase5_4_dataset_correction_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        correction_rows = list(csv.DictReader(file_obj))
    assert len(correction_rows) == 4
    assert {row["change_authorized"] for row in correction_rows} == {"false"}
    assert {row["identifier_type"] for row in correction_rows} == {
        "sha256",
        "lfs_oid_unverified",
    }


def test_output_generation_refuses_to_overwrite_existing_reports(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    existing = output_dir / "phase5_4_label_review_manifest.csv"
    existing.write_text("keep this\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        generate_review_manifests(manifest, duplicates, output_dir)

    assert existing.read_text(encoding="utf-8") == "keep this\n"
    assert not (output_dir / "phase5_4_dataset_correction_manifest.csv").exists()


def test_generated_csvs_are_deterministic(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"

    generate_review_manifests(manifest, duplicates, first)
    generate_review_manifests(manifest, duplicates, second)

    for name in (
        "phase5_4_label_review_manifest.csv",
        "phase5_4_dataset_correction_manifest.csv",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_output_generation_refuses_dataset_root(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()

    with pytest.raises(ValueError, match="outside protected dataset roots"):
        generate_review_manifests(
            manifest,
            duplicates,
            dataset_root / "reports",
            protected_roots=[dataset_root],
        )

    assert list(dataset_root.iterdir()) == []


def test_output_generation_rejects_input_overwrite_and_unsafe_paths(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)

    collision_manifest = tmp_path / "phase5_4_label_review_manifest.csv"
    collision_manifest.write_bytes(manifest.read_bytes())
    with pytest.raises(ValueError, match="cannot overwrite an input artifact"):
        generate_review_manifests(
            collision_manifest,
            duplicates,
            tmp_path,
            protected_roots=[],
        )

    unsafe = _manifest_row("../outside.png", "train", "Fighting")
    _write_csv(manifest, sorted(MANIFEST_REQUIRED_FIELDS), [unsafe])
    output_dir = tmp_path / "safe-output"
    with pytest.raises(ValueError, match="safe relative path"):
        generate_review_manifests(manifest, duplicates, output_dir)
    assert list(output_dir.iterdir()) == []


def test_duplicate_report_rejects_inconsistent_group_members(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)
    rows = []
    with duplicates.open(encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    rows[0]["duplicate_count"] = "3"
    _write_csv(duplicates, sorted(DUPLICATE_REQUIRED_FIELDS), rows)

    with pytest.raises(ValueError, match="inconsistent declared counts"):
        generate_review_manifests(manifest, duplicates, tmp_path / "reports")


def _verified_records(source_ids, label="Fighting"):
    return [
        {
            "source_namespace": "local-corpus-v1",
            "source_video_id": source_id,
            "source_video_id_status": "verified",
            "source_evidence": "reviewed source manifest",
            "label": label,
            "label_status": "verified",
            "label_evidence": "reviewed annotation guide",
        }
        for source_id in source_ids
    ]


def test_source_group_split_is_deterministic_and_keeps_each_group_whole():
    source_ids = ["recording-{:03d}".format(index) for index in range(120)]
    records = _verified_records(source_ids)

    first = propose_deterministic_group_splits(records)
    second = propose_deterministic_group_splits(reversed(records))

    assert first == second
    assert set(first) == {("local-corpus-v1", source_id) for source_id in source_ids}
    assert set(first.values()) == {"train", "validation", "test"}


def test_split_proposal_rejects_unverified_source_or_label_evidence():
    record = _verified_records(["source-a"])[0]
    record["source_video_id_status"] = "unverified"
    with pytest.raises(ValueError, match="verified source-video ID"):
        propose_deterministic_group_splits([record])

    record = _verified_records(["source-a"])[0]
    record["label_status"] = "unverified"
    with pytest.raises(ValueError, match="verified label"):
        propose_deterministic_group_splits([record])


def test_split_proposal_requires_each_label_in_all_three_partitions():
    with pytest.raises(ValueError, match="does not cover every label"):
        propose_deterministic_group_splits(_verified_records(["only-one-group"]))


def test_source_ids_are_scoped_by_verified_namespace():
    source_ids = ["recording-{:03d}".format(index) for index in range(120)]
    records = _verified_records(source_ids)
    records.extend(
        [
            dict(record, source_namespace="another-corpus-v1")
            for record in _verified_records(source_ids)
        ]
    )

    assignments = propose_deterministic_group_splits(records)

    assert ("local-corpus-v1", "recording-000") in assignments
    assert ("another-corpus-v1", "recording-000") in assignments
    assert len(assignments) == 240


def test_split_proposal_requires_nonempty_verified_groups_and_seed():
    with pytest.raises(ValueError, match="No verified source groups"):
        propose_deterministic_group_splits([])

    with pytest.raises(ValueError, match="non-empty string"):
        propose_deterministic_group_splits(_verified_records(["source"]), seed="")


def test_split_assignment_is_deterministic_for_same_seed():
    records = _verified_records(["recording-{:03d}".format(index) for index in range(120)])
    result = propose_deterministic_group_splits(records, seed="stable-seed")
    for identity, split in result.items():
        assert identity[0] == "local-corpus-v1"
        assert split in {"train", "validation", "test"}


def test_empty_manifest_creates_headers_without_claiming_remediation(tmp_path):
    manifest, duplicates = _fixtures(tmp_path)
    _write_csv(manifest, sorted(MANIFEST_REQUIRED_FIELDS), [])
    _write_csv(duplicates, sorted(DUPLICATE_REQUIRED_FIELDS), [])
    output_dir = tmp_path / "empty-reports"

    result = generate_review_manifests(manifest, duplicates, output_dir)

    assert result["media_paths_in_label_review_manifest"] == 0
    assert result["correction_manifest_rows"] == 0
    with (output_dir / "phase5_4_label_review_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        assert next(csv.reader(file_obj)) == LABEL_REVIEW_FIELDS
    with (output_dir / "phase5_4_dataset_correction_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file_obj:
        assert next(csv.reader(file_obj)) == CORRECTION_FIELDS
