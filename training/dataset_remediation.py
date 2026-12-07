"""Generate non-destructive Phase 5.4 review manifests from Phase 5.2 CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Optional, Sequence


MANIFEST_REQUIRED_FIELDS = {
    "relative_path",
    "file_type",
    "split",
    "class",
    "label_status",
    "source_status",
    "source_video_id",
    "source_video_id_candidate",
    "source_video_id_status",
    "annotation_status",
    "annotation_availability",
    "sha256",
    "lfs_oid",
    "lfs_object_status",
    "local_payload_available",
}
DUPLICATE_REQUIRED_FIELDS = {
    "finding_type",
    "duplicate_group_id",
    "relative_path",
    "split_candidate",
    "class_candidate",
    "file_type",
    "file_size_bytes",
    "sha256",
    "lfs_oid",
    "duplicate_count",
    "group_split_candidates",
    "group_class_candidates",
    "evidence_type",
    "confidence",
    "notes",
}
MEDIA_TYPES = {"image", "video"}
LABEL_REVIEW_FIELDS = [
    "relative_path",
    "file_type",
    "split_candidate",
    "directory_label_candidate",
    "label_status",
    "source_status",
    "source_video_id_candidate",
    "source_video_id_status",
    "annotation_availability",
    "annotation_status",
    "duplicate_group_ids",
    "duplicate_evidence",
    "review_priority",
    "review_reasons",
    "proposed_label",
    "proposed_source_video_id",
    "proposed_split",
    "review_decision",
    "reviewer_notes",
]
CORRECTION_FIELDS = [
    "relative_path",
    "duplicate_group_id",
    "identifier_type",
    "identifier",
    "duplicate_group_size",
    "split_candidate",
    "class_candidate",
    "group_split_candidates",
    "group_class_candidates",
    "file_type",
    "file_size_bytes",
    "sha256",
    "lfs_oid",
    "local_payload_available",
    "evidence_type",
    "confidence",
    "proposed_action",
    "proposed_label",
    "proposed_source_video_id",
    "proposed_split",
    "change_authorized",
    "review_status",
    "evidence_source",
    "reviewer_notes",
]


def _safe_relative_path(value: str, context: str) -> str:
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


def _require_columns(path: Path, required: set[str], description: str) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.reader(file_obj)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError("{} is empty".format(description)) from error
    missing = required - set(header)
    if missing:
        raise ValueError(
            "{} is missing columns: {}".format(
                description, ", ".join(sorted(missing))
            )
        )


def _pipe_join(values: Iterable[str]) -> str:
    return "|".join(sorted({value for value in values if value}))


def _duplicate_index(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], int]:
    _require_columns(path, DUPLICATE_REQUIRED_FIELDS, "Duplicate report")
    groups: dict[str, dict[str, Any]] = {}
    path_groups: dict[str, list[str]] = defaultdict(list)
    source_overlap_count = 0

    with path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        for line_number, row in enumerate(csv.DictReader(file_obj), start=2):
            if row["finding_type"] == "source_video_split_overlap":
                source_overlap_count += 1
                continue
            if row["finding_type"] != "exact_content_duplicate":
                continue
            group_id = row["duplicate_group_id"]
            if not group_id:
                raise ValueError(
                    "Duplicate report row {} has no duplicate_group_id".format(
                        line_number
                    )
                )
            relative_path = _safe_relative_path(
                row["relative_path"],
                "Duplicate report row {}".format(line_number),
            )
            try:
                declared_count = int(row["duplicate_count"])
                size = int(row["file_size_bytes"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Duplicate report row {} has invalid count or size".format(
                        line_number
                    )
                ) from error
            if declared_count < 2 or size < 0:
                raise ValueError(
                    "Duplicate report row {} has invalid count or size".format(
                        line_number
                    )
                )

            group = groups.setdefault(
                group_id,
                {
                    "declared_count": declared_count,
                    "members": [],
                    "splits": set(),
                    "classes": set(),
                    "evidence_types": set(),
                    "confidences": set(),
                    "sha256_values": set(),
                    "lfs_oids": set(),
                },
            )
            if group["declared_count"] != declared_count:
                raise ValueError(
                    "Duplicate group {} has inconsistent declared counts".format(
                        group_id
                    )
                )
            member = {
                "relative_path": relative_path,
                "split_candidate": row["split_candidate"],
                "class_candidate": row["class_candidate"],
                "file_type": row["file_type"],
                "file_size_bytes": row["file_size_bytes"],
                "sha256": row["sha256"],
                "lfs_oid": row["lfs_oid"],
                "evidence_type": row["evidence_type"],
                "confidence": row["confidence"],
                "notes": row["notes"],
            }
            group["members"].append(member)
            group["splits"].update(
                value for value in row["group_split_candidates"].split(";") if value
            )
            group["classes"].update(
                value for value in row["group_class_candidates"].split(";") if value
            )
            group["evidence_types"].add(row["evidence_type"])
            group["confidences"].add(row["confidence"])
            if row["sha256"]:
                group["sha256_values"].add(row["sha256"])
            if row["lfs_oid"]:
                group["lfs_oids"].add(row["lfs_oid"])
            path_groups[relative_path].append(group_id)

    for group_id, group in groups.items():
        if len(group["members"]) != group["declared_count"]:
            raise ValueError(
                "Duplicate group {} declares {} members but has {}".format(
                    group_id, group["declared_count"], len(group["members"])
                )
            )
        if len(group["sha256_values"]) > 1 or len(group["lfs_oids"]) > 1:
            raise ValueError("Duplicate group {} contains conflicting identifiers".format(group_id))
        group["members"].sort(
            key=lambda item: (item["relative_path"].casefold(), item["relative_path"])
        )
        group["cross_split"] = len(group["splits"]) > 1
        group["cross_class"] = len(group["classes"]) > 1
        group["sha256_confirmed"] = any(
            "SHA-256" in evidence for evidence in group["evidence_types"]
        ) and bool(group["sha256_values"])
        group["oid_unavailable"] = any(
            "LFS OID" in evidence and "unavailable" in evidence.lower()
            for evidence in group["evidence_types"]
        ) and not group["sha256_confirmed"]
        group["identifier_type"] = (
            "sha256"
            if group["sha256_confirmed"]
            else "lfs_oid_unverified"
            if group["oid_unavailable"]
            else "unknown_exact_identifier"
        )
        group["identifier"] = (
            next(iter(group["sha256_values"]))
            if group["sha256_confirmed"]
            else next(iter(group["lfs_oids"]), "")
        )
        group["evidence_type"] = _pipe_join(group["evidence_types"])
        group["confidence"] = _pipe_join(group["confidences"])
    return groups, path_groups, source_overlap_count


def _label_review_row(row: Mapping[str, str], groups_for_path: Sequence[str], groups: Mapping[str, Any]) -> dict[str, str]:
    relative_path = row["relative_path"]
    reasons = []
    duplicate_evidence = []
    priorities = []
    for group_id in sorted(set(groups_for_path)):
        group = groups[group_id]
        if group["cross_split"]:
            reasons.append("exact_identifier_spans_split_candidates")
            priorities.append("urgent_split_and_label_review")
        if group["cross_class"]:
            reasons.append("exact_identifier_spans_directory_label_candidates")
            priorities.append("urgent_cross_class_label_review")
        if group["oid_unavailable"]:
            reasons.append("repeated_lfs_oid_payload_unavailable")
            priorities.append("review_pointer_provenance_no_byte_confirmation")
        duplicate_evidence.append(
            "{}:{}:{}".format(
                group_id,
                group["identifier_type"],
                group["evidence_type"],
            )
        )
    if row["label_status"] != "verified":
        reasons.append("directory_label_unverified")
        priorities.append("dataset_wide_label_verification")
    if row["source_status"] != "verified":
        reasons.append("dataset_source_unverified")
    if row["source_video_id_status"] != "verified" or not row["source_video_id"]:
        reasons.append("source_video_identity_unverified")
    if row["annotation_status"] != "verified":
        reasons.append("annotation_status_unverified")
    if not row["class"]:
        reasons.append("no_directory_label_candidate")
    return {
        "relative_path": _safe_relative_path(relative_path, "Manifest path"),
        "file_type": row["file_type"],
        "split_candidate": row["split"] or "unknown",
        "directory_label_candidate": row["class"] or "unknown",
        "label_status": row["label_status"] or "unknown",
        "source_status": row["source_status"] or "unknown",
        "source_video_id_candidate": row["source_video_id_candidate"] or "unknown",
        "source_video_id_status": row["source_video_id_status"] or "unknown",
        "annotation_availability": row["annotation_availability"] or "unknown",
        "annotation_status": row["annotation_status"] or "unknown",
        "duplicate_group_ids": _pipe_join(groups_for_path),
        "duplicate_evidence": _pipe_join(duplicate_evidence),
        "review_priority": _pipe_join(priorities) or "dataset_wide_label_verification",
        "review_reasons": _pipe_join(reasons),
        "proposed_label": "unknown",
        "proposed_source_video_id": "unknown",
        "proposed_split": "unassigned_pending_source_verification",
        "review_decision": "pending",
        "reviewer_notes": "",
    }


def _correction_row(group_id: str, group: Mapping[str, Any], member: Mapping[str, str]) -> dict[str, str]:
    if group["cross_split"]:
        action = "human_review_exact_duplicate_across_split_candidates"
    elif group["cross_class"]:
        action = "human_review_exact_duplicate_across_class_candidates"
    else:
        action = "verify_repeated_lfs_oid_and_source_provenance"
    return {
        "relative_path": member["relative_path"],
        "duplicate_group_id": group_id,
        "identifier_type": group["identifier_type"],
        "identifier": group["identifier"],
        "duplicate_group_size": str(group["declared_count"]),
        "split_candidate": member["split_candidate"] or "unknown",
        "class_candidate": member["class_candidate"] or "unknown",
        "group_split_candidates": ";".join(sorted(group["splits"])),
        "group_class_candidates": ";".join(sorted(group["classes"])),
        "file_type": member["file_type"],
        "file_size_bytes": member["file_size_bytes"],
        "sha256": member["sha256"],
        "lfs_oid": member["lfs_oid"],
        "local_payload_available": "true" if group["sha256_confirmed"] else "false",
        "evidence_type": member["evidence_type"],
        "confidence": member["confidence"],
        "proposed_action": action,
        "proposed_label": "unknown",
        "proposed_source_video_id": "unknown",
        "proposed_split": "unassigned_pending_source_verification",
        "change_authorized": "false",
        "review_status": "pending_human_review",
        "evidence_source": "docs/phase5_2_duplicate_and_leakage_report.csv",
        "reviewer_notes": "",
    }


def _assert_output_safety(
    output_dir: Path,
    targets: Sequence[Path],
    input_paths: Sequence[Path],
    protected_roots: Sequence[Path],
) -> None:
    resolved_output = output_dir.resolve()
    for protected in protected_roots:
        if not protected.exists() or not protected.is_dir():
            raise ValueError(
                "Protected dataset root must be an existing directory: {}".format(
                    protected
                )
            )
        resolved_protected = protected.resolve()
        try:
            resolved_output.relative_to(resolved_protected)
        except ValueError:
            continue
        raise ValueError(
            "Proposal outputs must be outside protected dataset roots: {}".format(
                resolved_output
            )
        )
    resolved_inputs = {path.resolve() for path in input_paths}
    if any(target.resolve() in resolved_inputs for target in targets):
        raise ValueError("Proposal output cannot overwrite an input artifact")
    existing = [str(target) for target in targets if target.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite proposal outputs: {}".format(", ".join(existing))
        )


def generate_review_manifests(
    manifest_path: Path,
    duplicate_path: Path,
    output_dir: Path,
    protected_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Write deterministic CSV proposals without modifying input artifacts."""
    manifest_path = Path(manifest_path)
    duplicate_path = Path(duplicate_path)
    output_dir = Path(output_dir)
    _require_columns(manifest_path, MANIFEST_REQUIRED_FIELDS, "Dataset manifest")
    groups, path_groups, source_overlap_count = _duplicate_index(duplicate_path)
    output_paths = {
        "label_review_manifest": output_dir / "phase5_4_label_review_manifest.csv",
        "dataset_correction_manifest": output_dir / "phase5_4_dataset_correction_manifest.csv",
    }
    _assert_output_safety(
        output_dir,
        list(output_paths.values()),
        [manifest_path, duplicate_path],
        protected_roots,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    media_count = 0
    class_review_count = 0
    split_review_count = 0
    label_target = output_paths["label_review_manifest"]
    correction_target = output_paths["dataset_correction_manifest"]
    created_targets = []
    try:
        with label_target.open("x", encoding="utf-8", newline="") as file_obj:
            created_targets.append(label_target)
            writer = csv.DictWriter(
                file_obj,
                fieldnames=LABEL_REVIEW_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as source_obj:
                for line_number, row in enumerate(csv.DictReader(source_obj), start=2):
                    if row["file_type"] not in MEDIA_TYPES:
                        continue
                    relative_path = _safe_relative_path(
                        row["relative_path"],
                        "Dataset manifest row {}".format(line_number),
                    )
                    row["relative_path"] = relative_path
                    groups_for_path = path_groups.get(relative_path, [])
                    review_row = _label_review_row(row, groups_for_path, groups)
                    writer.writerow(review_row)
                    media_count += 1
                    class_review_count += any(
                        groups[group_id]["cross_class"] for group_id in groups_for_path
                    )
                    split_review_count += any(
                        groups[group_id]["cross_split"] for group_id in groups_for_path
                    )

        with correction_target.open("x", encoding="utf-8", newline="") as file_obj:
            created_targets.append(correction_target)
            writer = csv.DictWriter(
                file_obj,
                fieldnames=CORRECTION_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            correction_rows = 0
            for group_id in sorted(groups):
                group = groups[group_id]
                if not (
                    group["cross_split"]
                    or group["cross_class"]
                    or group["oid_unavailable"]
                ):
                    continue
                for member in group["members"]:
                    writer.writerow(_correction_row(group_id, group, member))
                    correction_rows += 1

    except (OSError, csv.Error, ValueError):
        for created in created_targets:
            try:
                created.unlink()
            except FileNotFoundError:
                pass
        raise

    summary = {
        "media_paths_in_label_review_manifest": media_count,
        "cross_class_review_paths": class_review_count,
        "cross_split_review_paths": split_review_count,
        "duplicate_group_count": len(groups),
        "correction_manifest_rows": correction_rows,
        "source_video_overlap_finding_rows": source_overlap_count,
        "all_proposals_only": True,
        "source_data_modified": False,
        "automatic_relabeling": False,
        "automatic_deletion_or_movement": False,
        "outputs": {key: str(path) for key, path in output_paths.items()},
    }
    return summary


def propose_deterministic_group_splits(
    records: Iterable[Mapping[str, Any]],
    seed: str = "anomoly-phase5.4-v1",
) -> dict[tuple[str, str], str]:
    """Assign verified source groups deterministically; reject unverified inputs."""
    if not isinstance(seed, str) or not seed:
        raise ValueError("Split seed must be a non-empty string")
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for index, record in enumerate(records, start=1):
        source_namespace = record.get("source_namespace")
        source_id = record.get("source_video_id")
        label = record.get("label")
        if (
            not isinstance(source_namespace, str)
            or not source_namespace.strip()
            or not isinstance(source_id, str)
            or not source_id.strip()
            or record.get("source_video_id_status") != "verified"
            or not record.get("source_evidence")
        ):
            raise ValueError(
                "Record {} lacks a verified source-video ID and evidence".format(index)
            )
        if (
            not isinstance(label, str)
            or not label.strip()
            or record.get("label_status") != "verified"
            or not record.get("label_evidence")
        ):
            raise ValueError(
                "Record {} lacks a verified label and evidence".format(index)
            )
        groups[(source_namespace.strip(), source_id.strip())].add(label.strip())
    if not groups:
        raise ValueError("No verified source groups were supplied")

    assignments: dict[tuple[str, str], str] = {}
    label_splits: dict[str, set[str]] = defaultdict(set)
    for source_namespace, source_id in sorted(groups):
        digest = hashlib.sha256(
            (seed + "\0" + source_namespace + "\0" + source_id).encode("utf-8")
        ).digest()
        fraction = int.from_bytes(digest[:4], "big") / float(2**32)
        if fraction < 0.70:
            split = "train"
        elif fraction < 0.85:
            split = "validation"
        else:
            split = "test"
        assignments[(source_namespace, source_id)] = split
        for label in groups[(source_namespace, source_id)]:
            label_splits[label].add(split)

    missing = {
        label: sorted({"train", "validation", "test"} - splits)
        for label, splits in label_splits.items()
        if splits != {"train", "validation", "test"}
    }
    if missing:
        raise ValueError(
            "Deterministic assignment does not cover every label in all splits: {}".format(
                json.dumps(missing, sort_keys=True)
            )
        )
    return assignments


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate read-only dataset remediation review proposals."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--duplicates", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help="Protected dataset root; proposal outputs must be outside it.",
    )
    arguments = parser.parse_args(argv)
    summary = generate_review_manifests(
        arguments.manifest,
        arguments.duplicates,
        arguments.output_dir,
        protected_roots=[arguments.dataset_root],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
