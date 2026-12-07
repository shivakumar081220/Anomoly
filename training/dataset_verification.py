"""Read-only verification helpers for Phase 5.2 dataset audit artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Optional, Sequence


REGISTRY_SCHEMA_VERSION = 1
MANIFEST_FIELDS = {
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
}
DUPLICATE_FIELDS = {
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
}
EVIDENCE_KINDS = {
    "repository_observation",
    "repository_claim",
    "human_review",
    "external_authoritative",
}
VERIFICATION_STATUSES = {"verified", "unverified", "restricted", "unknown"}
REVIEW_DECISIONS = {"pending", "accepted", "rejected", "needs_evidence"}
MEDIA_TYPES = {"image", "video"}
_DATASET_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _safe_relative_path(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{} must be a non-empty relative path".format(context))
    normalized = value.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(normalized)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {"", ".", ".."} for part in posix_path.parts)
    ):
        raise ValueError("{} must be a safe relative path".format(context))
    return posix_path.as_posix()


def _validate_evidence_list(
    evidence: Any,
    context: str,
    project_root: Optional[Path] = None,
) -> list[dict[str, str]]:
    if not isinstance(evidence, list):
        raise ValueError("{} must be a list".format(context))
    normalized = []
    for index, item in enumerate(evidence):
        item_context = "{}[{}]".format(context, index)
        if not isinstance(item, dict):
            raise ValueError("{} must be an object".format(item_context))
        artifact = _safe_relative_path(item.get("artifact"), item_context + ".artifact")
        locator = item.get("locator")
        kind = item.get("kind")
        if not isinstance(locator, str) or not locator.strip():
            raise ValueError("{} needs a non-empty locator".format(item_context))
        if kind not in EVIDENCE_KINDS:
            raise ValueError("{} has an unsupported evidence kind".format(item_context))
        if project_root is not None:
            root = project_root.resolve()
            artifact_path = (root / Path(*PurePosixPath(artifact).parts)).resolve()
            try:
                artifact_path.relative_to(root)
            except ValueError as error:
                raise ValueError("{} resolves outside the project".format(item_context)) from error
            if not artifact_path.is_file():
                raise ValueError("{} does not reference an existing file".format(item_context))
        normalized.append(
            {"artifact": artifact, "locator": locator.strip(), "kind": kind}
        )
    return normalized


def _require_evidence_for_verified(
    status: str,
    evidence: Sequence[Mapping[str, str]],
    review: Mapping[str, Any],
    context: str,
) -> None:
    if status != "verified":
        return
    has_reviewed_evidence = any(
        item["kind"] in {"human_review", "external_authoritative"}
        for item in evidence
    )
    if not has_reviewed_evidence:
        raise ValueError(
            "{} cannot be verified from repository claims alone".format(context)
        )
    if review.get("decision") != "accepted":
        raise ValueError("{} requires an accepted reviewer decision".format(context))
    if not review.get("reviewer") or review.get("reviewer") == "unknown":
        raise ValueError("{} requires a named reviewer".format(context))
    if not review.get("reviewed_at"):
        raise ValueError("{} requires a review date".format(context))


def validate_evidence_registry(
    registry: Any,
    project_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Validate registry structure without promoting any unverified claims."""
    if not isinstance(registry, dict):
        raise ValueError("Evidence registry must be a JSON object")
    if registry.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ValueError("Unsupported evidence registry schema_version")
    datasets = registry.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError("Evidence registry datasets must be a list")

    seen_ids = set()
    normalized_datasets = []
    required_sections = {
        "source": {"status", "provider", "official_source_url", "download_reference", "evidence"},
        "license": {
            "status",
            "verification_status",
            "reported_license",
            "commercial_use",
            "redistribution",
            "attribution",
            "derivative_work",
            "underlying_video_rights",
            "evidence",
        },
        "labels": {"status", "taxonomy", "evidence"},
        "annotations": {"status", "formats", "evidence"},
        "split": {"status", "assignment", "source_group_status", "evidence"},
        "review": {"decision", "reviewer", "reviewed_at"},
    }

    for index, dataset in enumerate(datasets):
        context = "datasets[{}]".format(index)
        if not isinstance(dataset, dict):
            raise ValueError("{} must be an object".format(context))
        dataset_id = dataset.get("dataset_id")
        if not isinstance(dataset_id, str) or not _DATASET_ID.fullmatch(dataset_id):
            raise ValueError("{} has an invalid dataset_id".format(context))
        if dataset_id in seen_ids:
            raise ValueError("Duplicate dataset_id: {}".format(dataset_id))
        seen_ids.add(dataset_id)

        review = dataset.get("review")
        if not isinstance(review, dict):
            raise ValueError("{}.review must be an object".format(context))
        if review.get("decision") not in REVIEW_DECISIONS:
            raise ValueError("{}.review.decision is unsupported".format(context))
        if review["decision"] == "accepted" and (
            not review.get("reviewer")
            or review.get("reviewer") == "unknown"
            or not review.get("reviewed_at")
        ):
            raise ValueError("Accepted review requires reviewer and reviewed_at")

        normalized = dict(dataset)
        for section_name, required_fields in required_sections.items():
            section = dataset.get(section_name)
            if not isinstance(section, dict):
                raise ValueError("{}.{} must be an object".format(context, section_name))
            missing = required_fields - set(section)
            if missing:
                raise ValueError(
                    "{}.{} is missing: {}".format(
                        context, section_name, ", ".join(sorted(missing))
                    )
                )
            normalized_section = dict(section)
            if section_name in {"source", "license", "labels", "annotations", "split"}:
                if section["status"] not in VERIFICATION_STATUSES:
                    raise ValueError("{}.{}.status is unsupported".format(context, section_name))
                if section_name == "license" and section["verification_status"] not in {
                    "verified",
                    "unverified",
                    "unknown",
                }:
                    raise ValueError("{}.license.verification_status is unsupported".format(context))
                evidence = _validate_evidence_list(
                    section["evidence"],
                    "{}.{}.evidence".format(context, section_name),
                    project_root,
                )
                normalized_section["evidence"] = evidence
                _require_evidence_for_verified(
                    section["status"],
                    evidence,
                    review,
                    "{}.{}".format(context, section_name),
                )
                if section_name == "license" and section["verification_status"] == "verified":
                    _require_evidence_for_verified(
                        "verified",
                        evidence,
                        review,
                        "{}.license".format(context),
                    )
                if section_name == "license" and section["status"] == "verified":
                    if section["verification_status"] != "verified":
                        raise ValueError("Verified license status needs verified verification_status")
                if section_name == "license":
                    for field in (
                        "commercial_use",
                        "redistribution",
                        "attribution",
                        "derivative_work",
                        "underlying_video_rights",
                    ):
                        if not isinstance(section[field], str) or not section[field].strip():
                            raise ValueError("{}.license.{} must be explicit".format(context, field))
            normalized[section_name] = normalized_section
        normalized_datasets.append(normalized)

    return {"schema_version": REGISTRY_SCHEMA_VERSION, "datasets": normalized_datasets}


def _split_values(value: str) -> set[str]:
    return {part.strip() for part in (value or "").split(";") if part.strip()}


def _read_csv_header(path: Path, required: set[str], description: str) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.reader(file_obj)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError("{} CSV is empty".format(description)) from error
    missing = required - set(header)
    if missing:
        raise ValueError(
            "{} CSV is missing columns: {}".format(
                description, ", ".join(sorted(missing))
            )
        )
    return header


def _summarize_manifest(
    manifest_path: Path,
    expected_labels: Optional[Sequence[str]],
) -> dict[str, Any]:
    _read_csv_header(manifest_path, MANIFEST_FIELDS, "Manifest")
    file_types = Counter()
    classes = Counter()
    splits = Counter()
    label_statuses = Counter()
    annotation_availability = Counter()
    annotation_statuses = Counter()
    metadata_file_types = Counter()
    pointer_statuses = Counter()
    lfs_object_statuses = Counter()
    media_payloads = Counter()
    source_id_statuses = Counter()
    filename_candidates = set()
    verified_source_ids = set()
    paths_seen = set()
    duplicate_paths = []
    unsafe_paths = []
    class_case_variants: dict[str, set[str]] = defaultdict(set)
    rows = 0
    media_count = 0
    annotation_file_count = 0
    metadata_file_count = 0

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        for line_number, row in enumerate(reader, start=2):
            rows += 1
            try:
                relative_path = _safe_relative_path(
                    row.get("relative_path"), "Manifest row {}".format(line_number)
                )
            except ValueError:
                unsafe_paths.append(line_number)
                continue
            if relative_path in paths_seen:
                duplicate_paths.append(relative_path)
            paths_seen.add(relative_path)

            file_type = row.get("file_type", "")
            file_types[file_type or "<unknown>"] += 1
            if file_type == "annotation":
                annotation_file_count += 1
            elif file_type == "metadata":
                metadata_file_count += 1
            if file_type not in MEDIA_TYPES:
                continue

            media_count += 1
            label = row.get("class") or "<none>"
            classes[label] += 1
            if label != "<none>":
                class_case_variants[label.casefold()].add(label)
            splits[row.get("split") or "<unknown>"] += 1
            label_statuses[row.get("label_status") or "<unknown>"] += 1
            annotation_availability[
                row.get("annotation_availability") or "<unknown>"
            ] += 1
            annotation_statuses[row.get("annotation_status") or "<unknown>"] += 1
            metadata_file_types[row.get("metadata_status") or "<unknown>"] += 1
            pointer_statuses[row.get("lfs_pointer_status") or "<unknown>"] += 1
            lfs_object_statuses[row.get("lfs_object_status") or "<unknown>"] += 1
            local = (row.get("local_payload_available") or "").casefold() == "true"
            has_hash = bool(row.get("sha256"))
            media_payloads["local_payload_available" if local else "local_payload_unavailable"] += 1
            media_payloads["sha256_available" if has_hash else "sha256_unavailable"] += 1
            source_status = row.get("source_video_id_status") or "<unknown>"
            source_id_statuses[source_status] += 1
            candidate = row.get("source_video_id_candidate")
            if candidate:
                filename_candidates.add(candidate)
            source_id = row.get("source_video_id")
            if source_id and source_status == "verified":
                verified_source_ids.add(source_id)

    case_conflicts = {
        key: sorted(values, key=lambda value: (value.casefold(), value))
        for key, values in class_case_variants.items()
        if len(values) > 1
    }
    taxonomy = {
        "assessment": "not_assessed_without_authoritative_taxonomy",
        "missing_expected_labels": [],
        "unexpected_observed_labels": [],
    }
    if expected_labels is not None:
        expected = {value.casefold() for value in expected_labels}
        observed = {value.casefold() for value in classes if value != "<none>"}
        taxonomy = {
            "assessment": "compared_to_caller_supplied_taxonomy_only",
            "missing_expected_labels": sorted(expected - observed),
            "unexpected_observed_labels": sorted(observed - expected),
        }

    return {
        "manifest_row_count": rows,
        "media_file_count": media_count,
        "file_type_counts": dict(sorted(file_types.items())),
        "directory_label_candidates": dict(
            sorted(classes.items(), key=lambda item: (item[0].casefold(), item[0]))
        ),
        "split_path_candidates": dict(sorted(splits.items())),
        "label_status_counts": dict(sorted(label_statuses.items())),
        "annotation_file_count": annotation_file_count,
        "metadata_file_count": metadata_file_count,
        "annotation_availability_counts": dict(sorted(annotation_availability.items())),
        "annotation_status_counts": dict(sorted(annotation_statuses.items())),
        "media_metadata_status_counts": dict(sorted(metadata_file_types.items())),
        "media_lfs_pointer_status_counts": dict(sorted(pointer_statuses.items())),
        "media_lfs_object_status_counts": dict(sorted(lfs_object_statuses.items())),
        "media_payload_status_counts": dict(sorted(media_payloads.items())),
        "source_video_id_status_counts": dict(sorted(source_id_statuses.items())),
        "filename_derived_source_candidate_count": len(filename_candidates),
        "verified_source_video_id_count": len(verified_source_ids),
        "directory_label_case_conflicts": case_conflicts,
        "taxonomy_comparison": taxonomy,
        "unsafe_manifest_path_row_count": len(unsafe_paths),
        "unsafe_manifest_path_line_examples": unsafe_paths[:10],
        "duplicate_manifest_path_count": len(duplicate_paths),
        "duplicate_manifest_path_examples": sorted(set(duplicate_paths))[:10],
    }


def _summarize_duplicates(duplicate_path: Path) -> dict[str, Any]:
    _read_csv_header(duplicate_path, DUPLICATE_FIELDS, "Duplicate report")
    groups: dict[str, dict[str, Any]] = {}
    source_findings = Counter()
    source_examples = []
    finding_rows = Counter()
    malformed_rows = []
    exact_path_rows = 0

    with duplicate_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        for line_number, row in enumerate(reader, start=2):
            finding_type = row.get("finding_type") or "<unknown>"
            finding_rows[finding_type] += 1
            if finding_type == "source_video_split_overlap":
                confidence = row.get("confidence") or "<unknown>"
                source_findings[confidence] += 1
                if len(source_examples) < 10:
                    source_examples.append(
                        {
                            "path": row.get("relative_path", ""),
                            "confidence": confidence,
                            "evidence_type": row.get("evidence_type", ""),
                            "notes": row.get("notes", ""),
                        }
                    )
                continue
            if finding_type != "exact_content_duplicate":
                continue
            exact_path_rows += 1
            group_id = row.get("duplicate_group_id")
            if not group_id:
                malformed_rows.append(line_number)
                continue
            group = groups.setdefault(
                group_id,
                {
                    "path_count": 0,
                    "splits": set(),
                    "classes": set(),
                    "evidence_types": set(),
                    "confidences": set(),
                    "sha256_present": False,
                    "lfs_oid_present": False,
                    "sample_paths": [],
                },
            )
            group["path_count"] += 1
            group["splits"].update(_split_values(row.get("group_split_candidates", "")))
            group["classes"].update(_split_values(row.get("group_class_candidates", "")))
            group["evidence_types"].add(row.get("evidence_type", ""))
            group["confidences"].add(row.get("confidence", ""))
            group["sha256_present"] |= bool(row.get("sha256"))
            group["lfs_oid_present"] |= bool(row.get("lfs_oid"))
            path = row.get("relative_path", "")
            if len(group["sample_paths"]) < 10:
                group["sample_paths"].append(path)

    exact_sha_groups = 0
    unavailable_oid_groups = 0
    cross_split_groups = 0
    cross_class_groups = 0
    cross_split_members = 0
    cross_class_members = 0
    for group in groups.values():
        sha_evidence = any("SHA-256" in item for item in group["evidence_types"])
        if sha_evidence and group["sha256_present"]:
            exact_sha_groups += 1
        elif group["lfs_oid_present"] and not sha_evidence:
            unavailable_oid_groups += 1
        if len(group["splits"]) > 1:
            cross_split_groups += 1
            cross_split_members += group["path_count"]
        if len(group["classes"]) > 1:
            cross_class_groups += 1
            cross_class_members += group["path_count"]

    return {
        "finding_row_counts": dict(sorted(finding_rows.items())),
        "exact_duplicate_path_row_count": exact_path_rows,
        "duplicate_group_count": len(groups),
        "sha256_confirmed_duplicate_group_count": exact_sha_groups,
        "repeated_lfs_oid_without_payload_confirmation_group_count": unavailable_oid_groups,
        "cross_split_exact_identifier_group_count": cross_split_groups,
        "cross_split_group_member_path_count": cross_split_members,
        "cross_class_exact_identifier_group_count": cross_class_groups,
        "cross_class_group_member_path_count": cross_class_members,
        "filename_or_source_overlap_confidence_counts": dict(sorted(source_findings.items())),
        "source_overlap_examples": source_examples,
        "duplicate_rows_missing_group_id": malformed_rows[:10],
    }


def audit_phase52_artifacts(
    manifest_path: Path,
    duplicate_path: Path,
    expected_labels: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Summarize existing audit CSVs using streaming reads; never writes files."""
    return {
        "schema_version": 1,
        "automatic_relabeling": False,
        "automatic_training": False,
        "manifest": _summarize_manifest(Path(manifest_path), expected_labels),
        "duplicates": _summarize_duplicates(Path(duplicate_path)),
    }


def iter_annotation_records(path: Path, format_name: str) -> Iterable[dict[str, Any]]:
    """Read CSV or JSON Lines annotation rows without changing the source file."""
    path = Path(path)
    normalized_format = format_name.casefold()
    if normalized_format == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file_obj:
            reader = csv.DictReader(file_obj)
            if reader.fieldnames is None:
                raise ValueError("Annotation CSV is empty")
            for line_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        "Annotation CSV row {} has more fields than its header".format(
                            line_number
                        )
                    )
                yield row
        return
    if normalized_format == "jsonl":
        with path.open("r", encoding="utf-8-sig") as file_obj:
            for line_number, line in enumerate(file_obj, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "Annotation JSONL line {} is malformed".format(line_number)
                    ) from error
                if not isinstance(row, dict):
                    raise ValueError(
                        "Annotation JSONL line {} must contain an object".format(
                            line_number
                        )
                    )
                yield row
        return
    raise ValueError("Unsupported annotation format: {}".format(format_name))


def validate_annotation_records(
    records: Iterable[Mapping[str, Any]],
    known_media_paths: Iterable[str],
    media_reference_field: str = "media_path",
    required_fields: Sequence[str] = (),
) -> dict[str, Any]:
    """Check declared fields and media references; infer no annotation meaning."""
    known_paths = {
        _safe_relative_path(path, "known media path") for path in known_media_paths
    }
    errors = []
    row_count = 0
    valid_reference_count = 0
    for row_number, record in enumerate(records, start=1):
        row_count += 1
        if not isinstance(record, Mapping):
            errors.append({"row": row_number, "issue": "row_not_object"})
            continue
        missing_fields = [
            field
            for field in required_fields
            if field not in record or record[field] is None or str(record[field]).strip() == ""
        ]
        if missing_fields:
            errors.append(
                {
                    "row": row_number,
                    "issue": "missing_required_fields",
                    "fields": list(missing_fields),
                }
            )
        try:
            reference = _safe_relative_path(
                record.get(media_reference_field),
                "annotation row {} media reference".format(row_number),
            )
        except ValueError:
            errors.append(
                {
                    "row": row_number,
                    "issue": "invalid_media_reference",
                    "field": media_reference_field,
                }
            )
            continue
        if reference not in known_paths:
            errors.append(
                {
                    "row": row_number,
                    "issue": "media_reference_not_found",
                    "path": reference,
                }
            )
        elif not missing_fields:
            valid_reference_count += 1
    return {
        "row_count": row_count,
        "valid_reference_count": valid_reference_count,
        "error_count": len(errors),
        "errors": errors,
        "annotation_semantics_verified": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only verification of Phase 5.2 CSV artifacts."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--duplicates", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    arguments = parser.parse_args(argv)

    with arguments.registry.open("r", encoding="utf-8") as file_obj:
        registry_data = json.load(file_obj)
    registry = validate_evidence_registry(registry_data, arguments.project_root)
    summary = audit_phase52_artifacts(arguments.manifest, arguments.duplicates)
    summary["registry_dataset_count"] = len(registry["datasets"])
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
