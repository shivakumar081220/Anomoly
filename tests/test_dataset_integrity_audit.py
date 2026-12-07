import hashlib
import csv
import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from training.dataset_integrity_audit import _sha256_file
from training.dataset_integrity_audit import _file_type
from training.dataset_integrity_audit import _safe_lfs_object_path
from training.dataset_integrity_audit import (
    PROJECT_ROOT,
    audit_dataset,
    audit_dataset_to_csv,
    parse_lfs_pointer,
    validate_review_config,
    write_audit_outputs,
)


def _write_image(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 2), color).save(path, format="PNG")


def _review_config():
    return {
        "schema_version": 1,
        "datasets": {
            ".": {
                "source_name": "Synthetic fixture",
                "source_url": "https://example.invalid/synthetic",
                "source_status": "verified",
                "source_evidence": "Synthetic test fixture.",
                "license_decision": "approved",
                "license_evidence": "Synthetic test fixture; no real media.",
                "license_attribution": "not applicable",
                "commercial_use": "not applicable",
                "redistribution": "not applicable",
                "labels_status": "verified",
                "label_evidence": "Fixture directory labels are test-only.",
                "annotation_status": "verified",
                "annotation_level": "video",
                "annotation_evidence": "Fixture label level is video-level.",
                "split_status": "verified",
                "split_evidence": "Fixture split directories are explicit.",
                "source_video_id_status": "verified",
                "source_video_id_evidence": "Fixture names use the audit's test pattern.",
            }
        },
    }


def _write_lfs_pointer(path, payload):
    oid = hashlib.sha256(payload).hexdigest()
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:{}\n"
        "size {}\n"
    ).format(oid, len(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pointer, encoding="ascii")
    return oid


def test_parse_lfs_pointer_and_reject_malformed_pointer():
    oid = "a" * 64
    contents = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:{}\n"
        "size 12\n"
    ).format(oid).encode("ascii")

    assert parse_lfs_pointer(contents) == {"oid": oid, "size_bytes": 12}
    assert parse_lfs_pointer(contents + b"size 12\n") is None
    assert parse_lfs_pointer(b"not an LFS pointer") is None
    assert parse_lfs_pointer(b"x" * 4097) is None


def test_source_manifest_and_annotation_files_are_distinguished():
    from pathlib import PurePosixPath

    assert _file_type(PurePosixPath("sources/source_manifest.csv")) == "metadata"
    assert _file_type(PurePosixPath("annotations/scene.csv")) == "annotation"


def test_review_config_rejects_path_traversal_prefix():
    with pytest.raises(ValueError, match="safe relative paths"):
        validate_review_config({"datasets": {"../outside": {}}})


def test_missing_lfs_objects_are_reported_without_fetching(tmp_path):
    dataset = tmp_path / "dataset"
    pointer_path = dataset / "train" / "Fighting" / "clip.mp4"
    oid = _write_lfs_pointer(pointer_path, b"synthetic-video-payload")

    results = audit_dataset(
        dataset,
        lfs_object_dir=tmp_path / "empty-lfs-store",
    )
    record = results["manifest"]["files"][0]

    assert record["lfs_oid"] == oid
    assert record["lfs_object_status"] == "missing"
    assert record["sha256"] is None
    assert any(
        item["issue"] == "missing_or_unavailable_lfs_payload"
        for item in results["review"]["items"]
    )
    assert not (tmp_path / "empty-lfs-store").exists()


def test_lfs_oid_duplicate_detection_and_cached_object_metadata(tmp_path):
    dataset = tmp_path / "dataset"
    payload = b"identical-local-object"
    oid = hashlib.sha256(payload).hexdigest()
    lfs_root = tmp_path / "lfs" / "objects"
    object_path = lfs_root / oid[:2] / oid[2:4] / oid
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(payload)
    _write_lfs_pointer(dataset / "train" / "Fighting" / "one.mp4", payload)
    _write_lfs_pointer(dataset / "train" / "Fighting" / "two.mp4", payload)

    results = audit_dataset(dataset, lfs_object_dir=lfs_root)
    duplicate = results["duplicates"]["duplicate_groups"][0]

    assert duplicate["hash"] == oid
    assert duplicate["hash_basis"] == "sha256"
    assert duplicate["duplicate_count"] == 2
    assert all(
        item["lfs_object_status"] == "present_and_hash_verified"
        and item["lfs_object_hash_verified"] is True
        for item in results["manifest"]["files"]
    )


def test_lfs_object_path_rejects_symlinked_parent(tmp_path, monkeypatch):
    oid = hashlib.sha256(b"payload").hexdigest()
    object_root = tmp_path / "objects"
    object_path = object_root / oid[:2] / oid[2:4] / oid
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(b"payload")
    symlinked_parent = object_root / oid[:2]
    original_is_symlink = Path.is_symlink

    def is_symlink(path):
        if path == symlinked_parent:
            return True
        return original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", is_symlink)

    with pytest.raises(ValueError, match="contains a symlink"):
        _safe_lfs_object_path(object_root, oid)


def test_cached_lfs_payload_with_wrong_hash_is_reported(tmp_path):
    dataset = tmp_path / "dataset"
    expected_payload = b"expected-payload"
    oid = _write_lfs_pointer(
        dataset / "train" / "Fighting" / "sample.mp4",
        expected_payload,
    )
    lfs_root = tmp_path / "lfs" / "objects"
    object_path = lfs_root / oid[:2] / oid[2:4] / oid
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(b"mismatch-payload")

    record = audit_dataset(dataset, lfs_object_dir=lfs_root)["manifest"]["files"][0]

    assert record["lfs_object_status"] == "hash_mismatch"
    assert record["lfs_object_hash_verified"] is False
    assert "SHA-256" in record["error"]


def test_cross_split_and_cross_class_exact_duplicates_are_confirmed(tmp_path):
    dataset = tmp_path / "dataset"
    payload = b"same-exact-image-payload"
    paths = (
        dataset / "train" / "Fighting" / "clip_a.png",
        dataset / "test" / "Fighting" / "clip_b.png",
        dataset / "train" / "Robbery" / "clip_c.png",
    )
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    results = audit_dataset(dataset)
    group = results["duplicates"]["duplicate_groups"][0]

    assert group["verification"] == "confirmed_exact_content_identifier"
    assert group["cross_split"] is True
    assert group["cross_class"] is True
    assert group["split_candidates"] == ["test", "train"]
    assert set(group["directory_label_candidates"]) == {"Fighting", "Robbery"}


def test_filename_overlap_is_reported_as_suspicion_not_confirmation(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "scene_x264_0001.png", (1, 2, 3))
    _write_image(dataset / "test" / "Fighting" / "scene_x264_0002.png", (4, 5, 6))

    results = audit_dataset(dataset)
    overlap = results["duplicates"]["source_video_split_overlaps"][0]

    assert overlap["verification"] == "filename_suspected"
    assert overlap["filename_candidate"] == "scene"
    assert overlap["source_video_id"] is None
    assert results["readiness"]["status"] == "BLOCKED_BY_LICENSE"


def test_unknown_labels_and_license_block_readiness(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "sample.png", (9, 8, 7))

    results = audit_dataset(dataset)
    record = results["manifest"]["files"][0]
    issues = {item["issue"] for item in results["review"]["items"]}

    assert record["existing_directory_label"] == "Fighting"
    assert record["label"] is None
    assert record["label_status"] == "unverified"
    assert record["license_decision"] == "unverified"
    assert results["readiness"]["status"] == "BLOCKED_BY_LICENSE"
    assert "unverified_labels" in issues
    assert "unresolved_license" in issues


def test_missing_annotations_are_separately_reviewed(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "sample.png", (1, 1, 1))

    results = audit_dataset(dataset)
    record = results["manifest"]["files"][0]

    assert record["annotation_availability"] == "not_detected"
    assert any(
        item["issue"] == "annotation_not_detected"
        for item in results["review"]["items"]
    )


def test_malformed_media_is_reported_without_crashing(tmp_path):
    dataset = tmp_path / "dataset"
    malformed = dataset / "train" / "Fighting" / "broken.png"
    malformed.parent.mkdir(parents=True)
    malformed.write_bytes(b"not a PNG")

    results = audit_dataset(dataset)
    record = results["manifest"]["files"][0]

    assert record["metadata"]["status"] == "unreadable"
    assert any(
        item["issue"] == "inaccessible_or_unreadable_files"
        for item in results["review"]["items"]
    )


def test_empty_dataset_is_not_ready(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    results = audit_dataset(empty)

    assert results["manifest"]["file_count"] == 0
    assert results["readiness"]["status"] == "NOT_READY"
    assert results["readiness"]["automatic_training"] is False


def test_verified_fixture_reaches_review_gate_only(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "source_a_x264_0001.png", (1, 1, 1))
    _write_image(dataset / "validation" / "Fighting" / "source_b_x264_0001.png", (2, 2, 2))
    _write_image(dataset / "test" / "Fighting" / "source_c_x264_0001.png", (3, 3, 3))

    results = audit_dataset(dataset, review_config=_review_config())

    assert results["readiness"]["status"] == "READY_FOR_REVIEW"
    assert results["readiness"]["automatic_training"] is False
    assert results["readiness"]["verified_source_groups_by_label_and_split"] == {
        "Fighting": {"train": 1, "validation": 1, "test": 1}
    }
    assert results["readiness"]["statistical_sample_size_threshold"] == (
        "not_set; human review required"
    )


def test_cross_split_duplicates_block_ready_review(tmp_path):
    dataset = tmp_path / "dataset"
    payload = Image.new("RGB", (2, 2), (10, 20, 30))
    train = dataset / "train" / "Fighting" / "source_a_x264_0001.png"
    test = dataset / "test" / "Fighting" / "source_a_x264_0001.png"
    train.parent.mkdir(parents=True, exist_ok=True)
    test.parent.mkdir(parents=True, exist_ok=True)
    payload.save(train, format="PNG")
    payload.save(test, format="PNG")

    results = audit_dataset(dataset, review_config=_review_config())

    assert results["readiness"]["status"] == "BLOCKED_BY_SPLIT_LEAKAGE"


def test_audit_and_output_writing_do_not_modify_source_data(tmp_path):
    dataset = tmp_path / "dataset"
    source = dataset / "train" / "Fighting" / "source_a_x264_0001.png"
    _write_image(source, (20, 30, 40))
    before = source.read_bytes()

    results = audit_dataset(dataset, review_config=_review_config())
    output_paths = write_audit_outputs(
        results,
        tmp_path / "audit-output",
        dataset,
    )

    assert source.read_bytes() == before
    assert set(output_paths) == {"manifest", "duplicates", "review", "readiness"}
    assert json.loads(Path(output_paths["manifest"]).read_text(encoding="utf-8"))[
        "files"
    ][0]["path"] == "train/Fighting/source_a_x264_0001.png"


def test_output_writer_refuses_to_overwrite_existing_reports(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "sample.png", (1, 2, 3))
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    existing = output_dir / "dataset_manifest.json"
    existing.write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_audit_outputs(audit_dataset(dataset), output_dir, dataset)

    assert existing.read_text(encoding="utf-8") == "keep me"


def test_output_writer_refuses_repository_output_path(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    protected_output = PROJECT_ROOT / ".phase5_1_test_output"

    with pytest.raises(ValueError, match="outside the project"):
        write_audit_outputs(
            audit_dataset(dataset),
            protected_output,
            dataset,
        )

    assert not protected_output.exists()


def test_review_config_requires_evidence_for_verified_license(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    invalid = {
        "datasets": {
            ".": {
                "license_decision": "approved",
            }
        }
    }

    with pytest.raises(ValueError, match="license_evidence"):
        audit_dataset(dataset, review_config=invalid)


def test_approved_license_requires_attribution_and_restriction_review(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    review = _review_config()
    review["datasets"]["."]["commercial_use"] = "unknown"

    with pytest.raises(ValueError, match="commercial_use"):
        audit_dataset(dataset, review_config=review)


def test_streaming_csv_audit_reports_malformed_and_missing_lfs(tmp_path):
    dataset = tmp_path / "dataset"
    pointer = dataset / "train" / "Fighting" / "missing.mp4"
    oid = _write_lfs_pointer(pointer, b"not locally cached")
    malformed = dataset / "train" / "Fighting" / "malformed.mp4"
    malformed.parent.mkdir(parents=True, exist_ok=True)
    malformed.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:not-an-oid\n",
        encoding="ascii",
    )

    summary, outputs = audit_dataset_to_csv(
        dataset,
        tmp_path / "audit",
        lfs_object_dir=tmp_path / "empty-lfs",
    )

    assert summary["valid_lfs_pointer_count"] == 1
    assert summary["malformed_lfs_pointer_count"] == 1
    assert summary["missing_or_unavailable_lfs_payload_count"] == 1
    assert summary["training_readiness"]["status"] == "BLOCKED_BY_LICENSE"
    with Path(outputs["manifest"]).open(encoding="utf-8-sig", newline="") as file_obj:
        rows = {row["relative_path"]: row for row in csv.DictReader(file_obj)}
    assert rows["train/Fighting/missing.mp4"]["lfs_oid"] == oid
    assert rows["train/Fighting/missing.mp4"]["sha256"] == ""
    assert rows["train/Fighting/missing.mp4"]["local_payload_available"] == "False"
    assert rows["train/Fighting/malformed.mp4"]["lfs_pointer_status"] == "malformed"


def test_streaming_csv_duplicate_report_and_deterministic_outputs(tmp_path):
    dataset = tmp_path / "dataset"
    payload = (17, 18, 19)
    _write_image(dataset / "train" / "Fighting" / "same.png", payload)
    _write_image(dataset / "test" / "Robbery" / "renamed.png", payload)
    source_before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in dataset.rglob("*")
        if path.is_file()
    }

    summary_a, outputs_a = audit_dataset_to_csv(dataset, tmp_path / "audit-a")
    summary_b, outputs_b = audit_dataset_to_csv(dataset, tmp_path / "audit-b")

    assert summary_a["exact_duplicate_group_count"] == 1
    assert summary_a["cross_split_duplicate_group_count"] == 1
    assert summary_a["cross_class_duplicate_group_count"] == 1
    assert summary_a["training_readiness"]["status"] == "BLOCKED_BY_LICENSE"
    for key in ("manifest", "duplicates", "review", "readiness"):
        assert Path(outputs_a[key]).read_bytes() == Path(outputs_b[key]).read_bytes()
    with Path(outputs_a["duplicates"]).open(encoding="utf-8-sig", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    duplicate_rows = [row for row in rows if row["finding_type"] == "exact_content_duplicate"]
    assert len(duplicate_rows) == 2
    assert {row["group_split_candidates"] for row in duplicate_rows} == {"test;train"}
    assert {row["group_class_candidates"] for row in duplicate_rows} == {"Fighting;Robbery"}
    assert source_before == {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in dataset.rglob("*")
        if path.is_file()
    }


def test_streaming_csv_distinguishes_filename_overlap_from_confirmed_leakage(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "scene_x264_0001.png", (1, 2, 3))
    _write_image(dataset / "test" / "Fighting" / "scene_x264_0002.png", (4, 5, 6))

    summary, outputs = audit_dataset_to_csv(dataset, tmp_path / "audit")

    assert summary["source_video_split_overlap_count"] == 1
    with Path(outputs["duplicates"]).open(encoding="utf-8-sig", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    finding = next(row for row in rows if row["finding_type"] == "source_video_split_overlap")
    assert finding["confidence"] == "low_filename_only"
    assert finding["evidence_type"] == "filename_suspected"
    assert finding["notes"] == "filename source candidate=scene"


def test_streaming_audit_skips_symlinks_and_refuses_dataset_output(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "secret.png"
    _write_image(outside_file, (1, 2, 3))
    try:
        (dataset / "linked.png").symlink_to(outside_file)
        (dataset / "external-dir").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this Windows configuration")

    with pytest.raises(ValueError, match="outside the project and dataset"):
        audit_dataset_to_csv(dataset, dataset / "reports")

    summary, outputs = audit_dataset_to_csv(dataset, tmp_path / "reports")
    with Path(outputs["manifest"]).open(encoding="utf-8-sig", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    assert summary["symlink_file_count"] == 1
    assert summary["symlink_directory_count"] == 1
    assert len(rows) == 1
    assert rows[0]["relative_path"] == "linked.png"
    assert rows[0]["is_symlink"] == "True"
    assert "secret.png" not in Path(outputs["manifest"]).read_text(encoding="utf-8-sig")
    assert outside_file.exists()


def test_streaming_audit_handles_empty_media_and_reports_missing_annotations(tmp_path):
    dataset = tmp_path / "dataset"
    empty_media = dataset / "train" / "Fighting" / "empty.png"
    empty_media.parent.mkdir(parents=True)
    empty_media.write_bytes(b"")

    summary, outputs = audit_dataset_to_csv(dataset, tmp_path / "audit")

    assert summary["accessible_media_payload_count"] == 1
    assert summary["unreadable_media_count"] == 1
    assert summary["metadata_file_count"] == 0
    assert summary["training_readiness"]["status"] == "BLOCKED_BY_LICENSE"
    with Path(outputs["review"]).open(encoding="utf-8-sig", newline="") as file_obj:
        issues = {row["issue"] for row in csv.DictReader(file_obj)}
    assert "annotation_not_detected" in issues
    assert "unreadable_media" in issues


def test_streaming_manifest_marks_late_sibling_annotation_candidate(tmp_path):
    dataset = tmp_path / "dataset"
    _write_image(dataset / "train" / "Fighting" / "sample.png", (4, 5, 6))
    annotation = dataset / "train" / "Fighting" / "sample.txt"
    annotation.parent.mkdir(parents=True, exist_ok=True)
    annotation.write_text("frame,label\n1,fighting\n", encoding="utf-8")

    _, outputs = audit_dataset_to_csv(dataset, tmp_path / "audit")

    with Path(outputs["manifest"]).open(encoding="utf-8-sig", newline="") as file_obj:
        rows = {row["relative_path"]: row for row in csv.DictReader(file_obj)}
    assert (
        rows["train/Fighting/sample.png"]["annotation_availability"]
        == "matched_sibling_candidate"
    )


def test_streaming_audit_counts_media_read_errors(monkeypatch, tmp_path):
    dataset = tmp_path / "dataset"
    inaccessible = dataset / "train" / "Fighting" / "unreadable.png"
    _write_image(inaccessible, (7, 8, 9))
    original_open = Path.open

    def denied_open(path, *args, **kwargs):
        if path == inaccessible:
            raise PermissionError("synthetic read denial")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)

    summary, outputs = audit_dataset_to_csv(dataset, tmp_path / "audit")

    assert summary["unreadable_media_count"] == 1
    with Path(outputs["review"]).open(encoding="utf-8-sig", newline="") as file_obj:
        issues = {row["issue"] for row in csv.DictReader(file_obj)}
    assert "unreadable_media" in issues


def test_sha256_reads_large_payload_in_bounded_chunks():
    payload = b"x" * (2 * 1024 * 1024 + 17)
    read_sizes = []

    class TrackingStream(BytesIO):
        def read(self, size=-1):
            read_sizes.append(size)
            assert size == 1024 * 1024
            return super().read(size)

    class FakePath:
        def open(self, mode):
            assert mode == "rb"
            return TrackingStream(payload)

    assert _sha256_file(FakePath()) == hashlib.sha256(payload).hexdigest()
    assert len(read_sizes) == 4
    assert all(size == 1024 * 1024 for size in read_sizes)