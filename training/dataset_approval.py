"""Non-destructive human review and training-readiness gates for Phase 5.5."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.dataset_remediation import propose_deterministic_group_splits


REVIEW_DECISIONS = {
    "pending",
    "confirmed_correct",
    "confirmed_incorrect",
    "needs_more_evidence",
    "excluded_pending_authorization",
}
CORRECTION_ACTIONS = {
    "keep_sample",
    "remove_duplicate_pending_authorization",
    "correct_label_pending_authorization",
    "move_split_pending_authorization",
    "needs_manual_review",
}
APPROVAL_STATUSES = {"pending", "approved", "rejected"}
PERMISSION_VALUES = {"PERMITTED", "PROHIBITED", "UNKNOWN"}
DEFAULT_SPLIT_SEED = "anomoly-phase5.5-v1"

MANIFEST_REQUIRED_FIELDS = {
    "relative_path",
    "file_type",
    "split",
    "class",
    "label_status",
    "source_video_id",
    "source_video_id_candidate",
    "source_video_id_status",
    "source_status",
    "local_payload_available",
    "lfs_object_status",
}
CORRECTION_REQUIRED_FIELDS = {
    "relative_path",
    "duplicate_group_id",
    "identifier_type",
    "duplicate_group_size",
    "group_split_candidates",
    "group_class_candidates",
    "proposed_action",
    "change_authorized",
    "evidence_source",
}

REVIEW_QUEUE_FIELDS = [
    "review_id",
    "sample_id",
    "relative_path",
    "existing_directory_label",
    "review_category",
    "priority_rank",
    "risk_categories",
    "reason",
    "evidence_reference",
    "detected_risk_status",
    "human_reviewed_evidence_status",
    "duplicate_group_ids",
    "payload_status",
    "review_decision",
    "reviewer_id",
    "reviewer_role",
    "review_timestamp",
    "reviewer_notes",
    "human_reviewed_evidence_reference",
    "approval_status",
    "human_approved_correction",
    "review_history_json",
]
LICENSE_FIELDS = [
    "dataset_id",
    "dataset_name",
    "source_reference",
    "license_name",
    "license_name_claim",
    "license_evidence_location",
    "commercial_use_permission",
    "research_use_permission",
    "redistribution_permission",
    "attribution_requirements",
    "restrictions",
    "verification_status",
    "review_decision",
    "reviewer_id",
    "reviewer_role",
    "review_timestamp",
    "review_evidence_reference",
    "reviewer_notes",
    "approval_status",
    "approval_reviewer_id",
    "approval_reviewer_role",
    "approval_timestamp",
    "approval_evidence_reference",
    "review_history_json",
]
PROVENANCE_FIELDS = [
    "provenance_review_id",
    "sample_id",
    "relative_path",
    "directory_label_candidate",
    "split_candidate",
    "candidate_evidence_type",
    "dataset_namespace_candidate",
    "filename_video_candidate",
    "candidate_status",
    "original_video_identifier",
    "verified_dataset_namespace",
    "original_source_filename",
    "source_documentation",
    "evidence_reference",
    "human_reviewed_evidence_reference",
    "verification_status",
    "review_decision",
    "reviewer_id",
    "reviewer_role",
    "review_timestamp",
    "reviewer_notes",
    "approval_status",
    "review_history_json",
]
DUPLICATE_APPROVAL_FIELDS = [
    "correction_id",
    "sample_id",
    "relative_path",
    "duplicate_group_id",
    "identifier_type",
    "identifier",
    "duplicate_group_size",
    "split_candidate",
    "class_candidate",
    "group_split_candidates",
    "group_class_candidates",
    "phase5_4_proposed_action",
    "proposed_action",
    "allowed_actions",
    "review_decision",
    "reviewer_id",
    "reviewer_role",
    "review_timestamp",
    "reviewer_notes",
    "human_reviewed_evidence_reference",
    "approval_status",
    "approval_reviewer_id",
    "approval_reviewer_role",
    "approval_timestamp",
    "approved_action",
    "approval_evidence_reference",
    "change_authorized",
    "review_history_json",
]
MEDIA_TYPES = {"image", "video"}
PRIORITY_NAMES = {
    1: "cross_class_duplicate",
    2: "train_test_exact_hash_overlap",
    3: "unavailable_or_unverifiable_payload",
    4: "ambiguous_or_missing_label",
    5: "routine_validation",
}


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
            "{} is missing columns: {}".format(description, ", ".join(sorted(missing)))
        )


def _safe_join(values: Iterable[str], separator: str = "|") -> str:
    return separator.join(sorted({value for value in values if value}))


def _sample_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()


def _parse_timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A timezone-aware ISO-8601 review timestamp is required")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Review timestamp must be ISO-8601") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Review timestamp must include a timezone")
    return timestamp


def _history(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_history = record.get("review_history_json", "[]")
    try:
        history = json.loads(raw_history) if isinstance(raw_history, str) else raw_history
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("review_history_json must contain a JSON list") from error
    if not isinstance(history, list) or any(not isinstance(item, dict) for item in history):
        raise ValueError("review_history_json must contain a JSON list of objects")
    return history


def validate_review_decision(decision: str) -> None:
    if not isinstance(decision, str) or decision not in REVIEW_DECISIONS:
        raise ValueError("Invalid review decision: {}".format(decision))


def append_review_event(
    record: Mapping[str, Any],
    decision: str,
    reviewer_id: str,
    reviewer_role: str,
    timestamp: str,
    evidence_reference: str,
    notes: str = "",
) -> dict[str, Any]:
    """Return a reviewed copy; keep existing events and never approve an action."""
    validate_review_decision(decision)
    for value, name in (
        (reviewer_id, "reviewer_id"),
        (reviewer_role, "reviewer_role"),
        (evidence_reference, "evidence_reference"),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("{} must be non-empty".format(name))
    _parse_timestamp(timestamp)
    updated = dict(record)
    history = _history(record)
    history.append(
        {
            "event_type": "review",
            "decision": decision,
            "reviewer_id": reviewer_id.strip(),
            "reviewer_role": reviewer_role.strip(),
            "timestamp": timestamp,
            "evidence_reference": evidence_reference.strip(),
            "notes": notes,
        }
    )
    updated.update(
        {
            "review_decision": decision,
            "reviewer_id": reviewer_id.strip(),
            "reviewer_role": reviewer_role.strip(),
            "review_timestamp": timestamp,
            "reviewer_notes": notes,
            "human_reviewed_evidence_reference": evidence_reference.strip(),
            "review_history_json": json.dumps(history, ensure_ascii=False, sort_keys=True),
        }
    )
    updated.setdefault("approval_status", "pending")
    if updated["approval_status"] != "pending":
        raise ValueError("Review decisions cannot alter an existing approval status")
    return updated


def _update_review_csv_row(
    csv_path: Path,
    key_field: str,
    key_value: str,
    updater: Any,
    protected_roots: Sequence[Path] = (),
) -> dict[str, str]:
    path = Path(csv_path)
    allowed_keys = {
        "phase5_5_prioritized_review_queue.csv": "review_id",
        "phase5_5_source_provenance_review.csv": "provenance_review_id",
        "phase5_5_duplicate_approval_registry.csv": "correction_id",
    }
    if allowed_keys.get(path.name) != key_field:
        raise ValueError("Only Phase 5.5 review registries can be updated")
    if not isinstance(key_value, str) or not key_value.strip():
        raise ValueError("Review record key must be non-empty")
    if not path.is_file():
        raise FileNotFoundError("Review registry does not exist: {}".format(path))
    resolved_path = path.resolve()
    for protected in protected_roots:
        try:
            resolved_path.relative_to(Path(protected).resolve())
        except ValueError:
            continue
        raise ValueError("Review registry must be outside protected dataset roots")

    temporary_path: Optional[str] = None
    updated_record: Optional[dict[str, str]] = None
    matched = 0
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or key_field not in reader.fieldnames:
                raise ValueError("Review registry is missing key column {}".format(key_field))
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=str(path.parent),
                prefix=path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = output.name
                writer = csv.DictWriter(
                    output,
                    fieldnames=reader.fieldnames,
                    lineterminator="\n",
                    extrasaction="raise",
                )
                writer.writeheader()
                for row in reader:
                    if row.get(key_field) == key_value:
                        matched += 1
                        row = updater(row)
                        updated_record = dict(row)
                    writer.writerow(row)
                output.flush()
                os.fsync(output.fileno())
        if matched != 1:
            raise ValueError(
                "Expected one review record for {}={}, found {}".format(
                    key_field, key_value, matched
                )
            )
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    if updated_record is None:
        raise RuntimeError("Review registry update produced no record")
    return updated_record


def record_review_in_csv(
    csv_path: Path,
    key_field: str,
    key_value: str,
    decision: str,
    reviewer_id: str,
    reviewer_role: str,
    timestamp: str,
    evidence_reference: str,
    notes: str = "",
    protected_roots: Sequence[Path] = (),
) -> dict[str, str]:
    """Persist one review event to an approved Phase 5.5 CSV, preserving history."""
    return _update_review_csv_row(
        csv_path,
        key_field,
        key_value,
        lambda row: append_review_event(
            row,
            decision,
            reviewer_id,
            reviewer_role,
            timestamp,
            evidence_reference,
            notes,
        ),
        protected_roots,
    )


def validate_provenance_record(record: Mapping[str, Any]) -> bool:
    if record.get("verification_status") != "verified":
        return False
    required = (
        record.get("review_decision") == "confirmed_correct",
        bool(record.get("original_video_identifier")),
        bool(record.get("verified_dataset_namespace")),
        bool(record.get("original_source_filename")),
        bool(record.get("source_documentation")),
        bool(record.get("human_reviewed_evidence_reference")),
        bool(record.get("reviewer_id")),
        bool(record.get("reviewer_role")),
        bool(record.get("review_timestamp")),
    )
    if not all(required):
        raise ValueError("Verified source identities require reviewed identity and evidence")
    _parse_timestamp(str(record["review_timestamp"]))
    return True


def record_provenance_identity_in_csv(
    csv_path: Path,
    provenance_review_id: str,
    decision: str,
    reviewer_id: str,
    reviewer_role: str,
    timestamp: str,
    evidence_reference: str,
    original_video_identifier: str = "",
    verified_dataset_namespace: str = "",
    original_source_filename: str = "",
    source_documentation: str = "",
    notes: str = "",
    protected_roots: Sequence[Path] = (),
) -> dict[str, str]:
    """Persist a sample-level source decision; only confirmed evidence verifies an ID."""
    def update(row: dict[str, str]) -> dict[str, Any]:
        updated = append_review_event(
            row,
            decision,
            reviewer_id,
            reviewer_role,
            timestamp,
            evidence_reference,
            notes,
        )
        identity = {
            "original_video_identifier": original_video_identifier,
            "verified_dataset_namespace": verified_dataset_namespace,
            "original_source_filename": original_source_filename,
            "source_documentation": source_documentation,
        }
        if decision == "confirmed_correct":
            missing = [
                key
                for key, value in identity.items()
                if not isinstance(value, str) or not value.strip()
            ]
            if missing:
                raise ValueError(
                    "Confirmed source identity requires: {}".format(", ".join(missing))
                )
            updated.update(identity)
            updated["verification_status"] = "verified"
        else:
            updated["verification_status"] = "unverified"
        validate_provenance_record(updated)
        return updated

    return _update_review_csv_row(
        csv_path,
        "provenance_review_id",
        provenance_review_id,
        update,
        protected_roots,
    )


def record_duplicate_approval_in_csv(
    csv_path: Path,
    correction_id: str,
    approval_status: str,
    reviewer_id: str,
    reviewer_role: str,
    timestamp: str,
    evidence_reference: str,
    action: str = "",
    protected_roots: Sequence[Path] = (),
) -> dict[str, str]:
    """Persist an approval/rejection decision; this never edits dataset files."""
    def update(row: dict[str, str]) -> dict[str, Any]:
        if approval_status == "approved":
            return approve_duplicate_action(
                row, action, reviewer_id, reviewer_role, timestamp, evidence_reference
            )
        if approval_status == "rejected":
            return reject_duplicate_action(
                row, reviewer_id, reviewer_role, timestamp, evidence_reference
            )
        raise ValueError("Correction decision must be approved or rejected")

    return _update_review_csv_row(
        csv_path,
        "correction_id",
        correction_id,
        update,
        protected_roots,
    )


def approve_duplicate_action(
    record: Mapping[str, Any],
    action: str,
    reviewer_id: str,
    reviewer_role: str,
    timestamp: str,
    approval_evidence_reference: str,
) -> dict[str, Any]:
    """Record an evidenced proposal approval without applying a dataset change."""
    if not isinstance(action, str) or action not in CORRECTION_ACTIONS:
        raise ValueError("Invalid correction action: {}".format(action))
    if record.get("review_decision") not in {"confirmed_correct", "confirmed_incorrect"}:
        raise ValueError("A completed human review is required before action approval")
    if not isinstance(approval_evidence_reference, str) or not approval_evidence_reference.strip():
        raise ValueError("Approval evidence is required")
    for value, name in ((reviewer_id, "reviewer_id"), (reviewer_role, "reviewer_role")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("{} must be non-empty".format(name))
    _parse_timestamp(timestamp)
    if record.get("approval_status", "pending") != "pending":
        raise ValueError("Correction approval is not pending")

    updated = dict(record)
    history = _history(record)
    history.append(
        {
            "event_type": "correction_approval",
            "action": action,
            "reviewer_id": reviewer_id.strip(),
            "reviewer_role": reviewer_role.strip(),
            "timestamp": timestamp,
            "approval_evidence_reference": approval_evidence_reference.strip(),
        }
    )
    updated.update(
        {
            "approval_status": "approved",
            "approval_reviewer_id": reviewer_id.strip(),
            "approval_reviewer_role": reviewer_role.strip(),
            "approval_timestamp": timestamp,
            "approved_action": action,
            "approval_evidence_reference": approval_evidence_reference.strip(),
            "review_history_json": json.dumps(history, ensure_ascii=False, sort_keys=True),
        }
    )
    validate_duplicate_approval_record(updated)
    return updated


def reject_duplicate_action(
    record: Mapping[str, Any],
    reviewer_id: str,
    reviewer_role: str,
    timestamp: str,
    rejection_evidence_reference: str,
) -> dict[str, Any]:
    """Record a human rejection while preserving the proposal and its history."""
    if record.get("review_decision") not in {"confirmed_correct", "confirmed_incorrect"}:
        raise ValueError("A completed human review is required before action rejection")
    if not isinstance(rejection_evidence_reference, str) or not rejection_evidence_reference.strip():
        raise ValueError("Rejection evidence is required")
    for value, name in ((reviewer_id, "reviewer_id"), (reviewer_role, "reviewer_role")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("{} must be non-empty".format(name))
    _parse_timestamp(timestamp)
    if record.get("approval_status", "pending") != "pending":
        raise ValueError("Correction approval is not pending")

    updated = dict(record)
    history = _history(record)
    history.append(
        {
            "event_type": "correction_rejection",
            "reviewer_id": reviewer_id.strip(),
            "reviewer_role": reviewer_role.strip(),
            "timestamp": timestamp,
            "rejection_evidence_reference": rejection_evidence_reference.strip(),
        }
    )
    updated.update(
        {
            "approval_status": "rejected",
            "approval_reviewer_id": reviewer_id.strip(),
            "approval_reviewer_role": reviewer_role.strip(),
            "approval_timestamp": timestamp,
            "approved_action": "",
            "approval_evidence_reference": rejection_evidence_reference.strip(),
            "review_history_json": json.dumps(history, ensure_ascii=False, sort_keys=True),
        }
    )
    validate_duplicate_approval_record(updated)
    return updated


def validate_duplicate_approval_record(record: Mapping[str, Any]) -> None:
    status = record.get("approval_status", "pending")
    if not isinstance(status, str) or status not in APPROVAL_STATUSES:
        raise ValueError("Invalid approval_status")
    if not isinstance(record.get("review_decision"), str) or record.get("review_decision") not in REVIEW_DECISIONS:
        raise ValueError("Invalid review_decision")
    approved_action = record.get("approved_action", "")
    if status in {"approved", "rejected"}:
        required = (
            bool(record.get("approval_evidence_reference")),
            bool(record.get("approval_reviewer_id")),
            bool(record.get("approval_reviewer_role")),
            bool(record.get("approval_timestamp")),
            record.get("review_decision") in {"confirmed_correct", "confirmed_incorrect"},
        )
        if not all(required):
            raise ValueError("Correction decisions require human review and evidence")
        _parse_timestamp(str(record["approval_timestamp"]))
        if status == "approved" and approved_action not in CORRECTION_ACTIONS:
            raise ValueError("Approved corrections require a valid approved_action")
        if status == "rejected" and approved_action:
            raise ValueError("Rejected corrections cannot contain approved_action")
    elif any(
        record.get(field)
        for field in (
            "approved_action",
            "approval_evidence_reference",
            "approval_reviewer_id",
            "approval_reviewer_role",
            "approval_timestamp",
        )
    ):
        raise ValueError("A pending correction cannot contain a recorded approval decision")


def validate_license_record(record: Mapping[str, Any]) -> bool:
    """Validate recorded licensing facts; unknown or claimed terms are not grants."""
    permissions = (
        record.get("commercial_use_permission", "UNKNOWN"),
        record.get("research_use_permission", "UNKNOWN"),
        record.get("redistribution_permission", "UNKNOWN"),
    )
    if any(
        not isinstance(permission, str) or permission not in PERMISSION_VALUES
        for permission in permissions
    ):
        raise ValueError("License permissions must be PERMITTED, PROHIBITED, or UNKNOWN")
    if record.get("verification_status") != "verified":
        return False
    required = (
        bool(record.get("license_name")),
        bool(record.get("license_evidence_location")),
        record.get("review_decision") == "confirmed_correct",
        bool(record.get("reviewer_id")),
        bool(record.get("review_timestamp")),
        bool(record.get("review_evidence_reference")),
        record.get("approval_status") == "approved",
        bool(record.get("approval_reviewer_id")),
        bool(record.get("approval_reviewer_role")),
        bool(record.get("approval_timestamp")),
        bool(record.get("approval_evidence_reference")),
        all(permission != "UNKNOWN" for permission in permissions),
    )
    if not all(required):
        raise ValueError("Verified license records require explicit terms and review evidence")
    _parse_timestamp(str(record["review_timestamp"]))
    _parse_timestamp(str(record["approval_timestamp"]))
    return True


def license_permits_use(record: Mapping[str, Any], intended_use: str = "research") -> bool:
    permission_field = {
        "research": "research_use_permission",
        "commercial": "commercial_use_permission",
        "redistribution": "redistribution_permission",
    }.get(intended_use)
    if permission_field is None:
        raise ValueError("Unsupported intended use: {}".format(intended_use))
    return validate_license_record(record) and record.get(permission_field) == "PERMITTED"


READINESS_CONDITIONS = (
    ("license", "Dataset licensing is verified and permits the intended use."),
    ("payloads", "Required media payloads are available and verified."),
    ("labels", "Required labels have passed human review."),
    ("cross_class_duplicates", "Cross-class duplicate issues are resolved."),
    ("train_test_leakage", "Train/test duplicate leakage is resolved."),
    ("source_identities", "Applicable source-video identities are verified."),
    ("split_approval", "A deterministic split has been reviewed and approved."),
    ("approval_evidence", "All required approval evidence is recorded."),
)


def evaluate_training_readiness(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed: every gate needs an explicit True and an evidence reference."""
    checks = []
    blockers = []
    for key, description in READINESS_CONDITIONS:
        item = evidence.get(key, {})
        passed = isinstance(item, Mapping) and item.get("passed") is True
        references_value = item.get("evidence_references", []) if isinstance(item, Mapping) else []
        if isinstance(references_value, str):
            references = [references_value] if references_value.strip() else []
        elif isinstance(references_value, Sequence):
            references = [str(value) for value in references_value if str(value).strip()]
        else:
            references = []
        passed = passed and bool(references)
        check = {
            "condition": key,
            "description": description,
            "status": "PASS" if passed else "FAIL",
            "evidence_references": references,
        }
        checks.append(check)
        if not passed:
            blockers.append(
                {
                    "condition": key,
                    "description": description,
                    "evidence_references": references,
                }
            )
    decision = "GO" if not blockers else "NO-GO"
    return {"decision": decision, "checks": checks, "blockers": blockers}


def current_readiness_evidence() -> dict[str, dict[str, Any]]:
    """Evidence-backed status from the audited Phase 5.2-5.4 artifacts."""
    return {
        "license": {
            "passed": False,
            "evidence_references": ["docs/phase5_3_license_verification_report.md"],
        },
        "payloads": {
            "passed": False,
            "evidence_references": ["docs/phase5_2_full_dataset_audit_report.md"],
        },
        "labels": {
            "passed": False,
            "evidence_references": ["docs/phase5_4_label_review_manifest.csv"],
        },
        "cross_class_duplicates": {
            "passed": False,
            "evidence_references": ["docs/phase5_4_duplicate_resolution_report.md"],
        },
        "train_test_leakage": {
            "passed": False,
            "evidence_references": ["docs/phase5_3_split_verification_report.md"],
        },
        "source_identities": {
            "passed": False,
            "evidence_references": ["docs/phase5_4_source_video_provenance_report.md"],
        },
        "split_approval": {
            "passed": False,
            "evidence_references": ["docs/phase5_4_proposed_split_plan.md"],
        },
        "approval_evidence": {
            "passed": False,
            "evidence_references": ["docs/phase5_4_readiness_decision.md"],
        },
    }


def build_split_proposal(
    records: Iterable[Mapping[str, Any]],
    duplicate_groups: Optional[Iterable[Mapping[str, Any]]] = None,
    seed: str = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """Return BLOCKED until source, label, and complete duplicate evidence exist."""
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("Split seed must be a non-empty string")
    materialized = list(records)
    base: dict[str, Any] = {
        "status": "BLOCKED",
        "approval_status": "pending",
        "random_seed": seed,
        "grouping_strategy": "SHA-256(seed NUL dataset_namespace NUL source_video_id)",
        "dataset_namespaces": sorted(
            {
                str(record.get("source_namespace", "")).strip()
                for record in materialized
                if record.get("source_namespace")
            }
        ),
        "sample_count": len(materialized),
        "source_group_count": 0,
        "sample_counts_by_split": {},
        "class_distribution_by_split": {},
        "duplicate_leakage_check": {"status": "BLOCKED", "groups_checked": 0},
        "assignments": {},
        "blockers": [],
    }
    if not materialized:
        base["blockers"].append("No verified source records were supplied.")
        return base
    if duplicate_groups is None:
        base["blockers"].append("Complete duplicate-group evidence was not supplied.")
        return base
    try:
        assignments = propose_deterministic_group_splits(materialized, seed=seed)
    except ValueError as error:
        base["blockers"].append(str(error))
        return base

    sample_assignments: dict[str, str] = {}
    counts: Counter[str] = Counter()
    distributions: dict[str, Counter[str]] = {
        split: Counter() for split in ("train", "validation", "test")
    }
    for record in materialized:
        namespace = str(record["source_namespace"]).strip()
        source_id = str(record["source_video_id"]).strip()
        relative_path = _safe_relative_path(
            str(record["relative_path"]), "Split proposal record"
        )
        split = assignments[(namespace, source_id)]
        sample_assignments[relative_path] = split
        counts[split] += 1
        distributions[split][str(record["label"]).strip()] += 1

    groups_checked = 0
    leakage_findings = []
    for group in duplicate_groups:
        group_paths = group.get("relative_paths", group.get("paths", []))
        if not isinstance(group_paths, Sequence) or isinstance(group_paths, str):
            raise ValueError("Duplicate group paths must be a sequence")
        normalized = [
            _safe_relative_path(str(path), "Duplicate group path") for path in group_paths
        ]
        groups_checked += 1
        splits = {sample_assignments[path] for path in normalized if path in sample_assignments}
        missing_paths = sorted(set(normalized) - set(sample_assignments))
        if len(splits) > 1 or missing_paths:
            leakage_findings.append(
                {
                    "group_id": str(group.get("group_id", "unknown")),
                    "splits": sorted(splits),
                    "unassigned_paths": missing_paths,
                }
            )
    if leakage_findings:
        base["blockers"].append("Duplicate groups cross or lack split assignments.")
        base["duplicate_leakage_check"] = {
            "status": "FAIL",
            "groups_checked": groups_checked,
            "findings": leakage_findings,
        }
        return base

    base.update(
        {
            "status": "PROPOSED_PENDING_REVIEW",
            "source_group_count": len(assignments),
            "sample_counts_by_split": {
                split: counts[split] for split in ("train", "validation", "test")
            },
            "class_distribution_by_split": {
                split: dict(sorted(distributions[split].items()))
                for split in ("train", "validation", "test")
            },
            "duplicate_leakage_check": {
                "status": "PASS",
                "groups_checked": groups_checked,
            },
            "assignments": dict(sorted(sample_assignments.items())),
        }
    )
    return base


def _assert_output_safety(
    output_dir: Path,
    targets: Sequence[Path],
    input_paths: Sequence[Path],
    protected_roots: Sequence[Path],
) -> None:
    resolved_output = output_dir.resolve()
    for protected in protected_roots:
        if not protected.exists() or not protected.is_dir():
            raise ValueError("Protected dataset root is not an existing directory")
        try:
            resolved_output.relative_to(protected.resolve())
        except ValueError:
            continue
        raise ValueError("Approval registry outputs must be outside the dataset root")
    resolved_inputs = {path.resolve() for path in input_paths}
    if any(target.resolve() in resolved_inputs for target in targets):
        raise ValueError("Approval outputs cannot overwrite input artifacts")
    existing = [str(target) for target in targets if target.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite Phase 5.5 outputs: {}".format(", ".join(existing))
        )


def _load_corrections(path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    _require_columns(path, CORRECTION_REQUIRED_FIELDS, "Phase 5.4 correction manifest")
    path_flags: dict[str, dict[str, Any]] = {}
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        for line_number, row in enumerate(csv.DictReader(file_obj), start=2):
            relative_path = _safe_relative_path(
                row["relative_path"], "Correction manifest row {}".format(line_number)
            )
            if row["change_authorized"].strip().lower() != "false":
                raise ValueError(
                    "Phase 5.4 correction row {} is unexpectedly authorized".format(
                        line_number
                    )
                )
            classes = {value for value in row["group_class_candidates"].split(";") if value}
            splits = {value.casefold() for value in row["group_split_candidates"].split(";") if value}
            is_exact_hash = row["identifier_type"] == "sha256"
            entry = path_flags.setdefault(
                relative_path,
                {"group_ids": set(), "cross_class": False, "cross_split": False},
            )
            entry["group_ids"].add(row["duplicate_group_id"])
            entry["cross_class"] = entry["cross_class"] or len(classes) > 1
            entry["cross_split"] = entry["cross_split"] or (
                is_exact_hash and {"train", "test"}.issubset(splits)
            )
            rows.append(dict(row, relative_path=relative_path))
    return path_flags, rows


def _load_license_candidates(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file_obj:
        registry = json.load(file_obj)
    if not isinstance(registry, Mapping):
        raise ValueError("Phase 5.3 evidence registry must contain a JSON object")
    datasets = registry.get("datasets")
    if not isinstance(datasets, list) or any(
        not isinstance(dataset, Mapping) for dataset in datasets
    ):
        raise ValueError("Phase 5.3 evidence registry must contain a datasets list")
    return datasets


def _license_row(dataset: Mapping[str, Any]) -> dict[str, str]:
    source = dataset.get("source", {})
    license_info = dataset.get("license", {})
    source_urls = []
    official = source.get("official_source_url")
    if official:
        source_urls.append(str(official))
    source_urls.extend(
        str(value)
        for value in source.get("recorded_candidate_reference_urls", [])
        if value
    )
    evidence = [
        "{}#{}".format(item.get("artifact", ""), item.get("locator", ""))
        for item in license_info.get("evidence", [])
        if item.get("artifact")
    ]
    restrictions = [
        str(license_info.get("derivative_work", "unknown")),
        "Underlying-video rights: {}".format(
            license_info.get("underlying_video_rights", "unknown")
        ),
        str(license_info.get("claim_notes", "")),
    ]
    return {
        "dataset_id": str(dataset.get("dataset_id", "")),
        "dataset_name": str(dataset.get("dataset_name", "")),
        "source_reference": _safe_join(source_urls),
        "license_name": "",
        "license_name_claim": str(license_info.get("reported_license", "")),
        "license_evidence_location": _safe_join(evidence),
        "commercial_use_permission": "UNKNOWN",
        "research_use_permission": "UNKNOWN",
        "redistribution_permission": "UNKNOWN",
        "attribution_requirements": str(license_info.get("attribution", "unknown")),
        "restrictions": " | ".join(item for item in restrictions if item),
        "verification_status": "unverified",
        "review_decision": "pending",
        "reviewer_id": "",
        "reviewer_role": "",
        "review_timestamp": "",
        "review_evidence_reference": "",
        "reviewer_notes": "",
        "approval_status": "pending",
        "approval_reviewer_id": "",
        "approval_reviewer_role": "",
        "approval_timestamp": "",
        "approval_evidence_reference": "",
        "review_history_json": "[]",
    }


def generate_approval_registries(
    manifest_path: Path,
    correction_path: Path,
    evidence_registry_path: Path,
    output_dir: Path,
    protected_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Generate pending-only Phase 5.5 registries from reviewed Phase 5.2-5.4 inputs."""
    manifest_path = Path(manifest_path)
    correction_path = Path(correction_path)
    evidence_registry_path = Path(evidence_registry_path)
    output_dir = Path(output_dir)
    _require_columns(manifest_path, MANIFEST_REQUIRED_FIELDS, "Phase 5.2 dataset manifest")
    correction_flags, correction_rows = _load_corrections(correction_path)
    license_candidates = _load_license_candidates(evidence_registry_path)
    targets = {
        "review_queue": output_dir / "phase5_5_prioritized_review_queue.csv",
        "license_registry": output_dir / "phase5_5_license_verification_registry.csv",
        "provenance_review": output_dir / "phase5_5_source_provenance_review.csv",
        "duplicate_registry": output_dir / "phase5_5_duplicate_approval_registry.csv",
    }
    _assert_output_safety(
        output_dir,
        list(targets.values()),
        [manifest_path, correction_path, evidence_registry_path],
        protected_roots,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    queue_counts: Counter[int] = Counter()
    risk_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    split_candidate_counts: Counter[str] = Counter()
    filename_candidates: set[str] = set()
    samples_without_filename_candidate = 0
    media_count = 0
    try:
        with targets["review_queue"].open("x", encoding="utf-8", newline="") as output:
            created.append(targets["review_queue"])
            writer = csv.DictWriter(output, fieldnames=REVIEW_QUEUE_FIELDS, lineterminator="\n")
            writer.writeheader()
            with targets["provenance_review"].open(
                "x", encoding="utf-8", newline=""
            ) as provenance_output:
                created.append(targets["provenance_review"])
                provenance_writer = csv.DictWriter(
                    provenance_output,
                    fieldnames=PROVENANCE_FIELDS,
                    lineterminator="\n",
                )
                provenance_writer.writeheader()
                with manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
                    for line_number, row in enumerate(csv.DictReader(source), start=2):
                        if row["file_type"] not in MEDIA_TYPES:
                            continue
                        relative_path = _safe_relative_path(
                            row["relative_path"], "Dataset manifest row {}".format(line_number)
                        )
                        available_value = row["local_payload_available"].strip().lower()
                        if available_value not in {"true", "false"}:
                            raise ValueError(
                                "Dataset manifest row {} has invalid payload availability".format(
                                    line_number
                                )
                            )
                        available = available_value == "true"
                        flags = correction_flags.get(
                            relative_path,
                            {"group_ids": set(), "cross_class": False, "cross_split": False},
                        )
                        categories = []
                        if flags["cross_class"]:
                            categories.append("cross_class_duplicate")
                        if flags["cross_split"]:
                            categories.append("train_test_exact_hash_overlap")
                        if not available:
                            categories.append("unavailable_or_unverifiable_payload")
                        label = row["class"].strip()
                        if not label:
                            categories.append("ambiguous_or_missing_label")
                        if not categories:
                            categories.append("routine_validation")
                        priority = next(
                            rank for rank, name in PRIORITY_NAMES.items() if name in categories
                        )
                        primary = PRIORITY_NAMES[priority]
                        queue_counts[priority] += 1
                        for category in categories:
                            risk_counts[category] += 1
                        label_counts[label or "unknown"] += 1
                        split_candidate_counts[row["split"].strip() or "unknown"] += 1
                        payload_status = (
                            "available_and_phase5_2_verified"
                            if available and row["lfs_object_status"] == "present_and_hash_verified"
                            else "available_but_not_hash_verified"
                            if available
                            else "unavailable"
                        )
                        if not available:
                            reason = "Local media payload was unavailable in the Phase 5.2 audit."
                        elif not label:
                            reason = "No directory-label candidate is recorded for this media path."
                        elif flags["cross_class"]:
                            reason = "Exact-hash group spans multiple candidate labels; no label is adjudicated."
                        elif flags["cross_split"]:
                            reason = "Exact-hash group spans train/test path candidates."
                        else:
                            reason = "Routine human verification remains pending."
                        refs = ["docs/phase5_2_dataset_manifest.csv"]
                        if flags["group_ids"]:
                            refs.append("docs/phase5_4_dataset_correction_manifest.csv")
                        writer.writerow(
                            {
                                "review_id": _sample_id(relative_path),
                                "sample_id": _sample_id(relative_path),
                                "relative_path": relative_path,
                                "existing_directory_label": label or "unknown",
                                "review_category": primary,
                                "priority_rank": str(priority),
                                "risk_categories": "|".join(categories),
                                "reason": reason,
                                "evidence_reference": "|".join(refs),
                                "detected_risk_status": "automatically_detected",
                                "human_reviewed_evidence_status": "not_reviewed",
                                "duplicate_group_ids": _safe_join(flags["group_ids"]),
                                "payload_status": payload_status,
                                "review_decision": "pending",
                                "reviewer_id": "",
                                "reviewer_role": "",
                                "review_timestamp": "",
                                "reviewer_notes": "",
                                "human_reviewed_evidence_reference": "",
                                "approval_status": "pending",
                                "human_approved_correction": "false",
                                "review_history_json": "[]",
                            }
                        )
                        candidate = row["source_video_id_candidate"].strip()
                        if candidate:
                            filename_candidates.add(candidate)
                        else:
                            samples_without_filename_candidate += 1
                        provenance_writer.writerow(
                            {
                                "provenance_review_id": hashlib.sha256(
                                    ("provenance\0" + relative_path).encode("utf-8")
                                ).hexdigest(),
                                "sample_id": _sample_id(relative_path),
                                "relative_path": relative_path,
                                "directory_label_candidate": label or "unknown",
                                "split_candidate": row["split"].strip() or "unknown",
                                "candidate_evidence_type": "filename_heuristic_unverified"
                                if candidate
                                else "no_filename_candidate_detected",
                                "dataset_namespace_candidate": "local collection; exact source/version unverified",
                                "filename_video_candidate": candidate,
                                "candidate_status": "unverified_filename_candidate"
                                if candidate
                                else "no_candidate_detected",
                                "original_video_identifier": "",
                                "verified_dataset_namespace": "",
                                "original_source_filename": "",
                                "source_documentation": "",
                                "evidence_reference": "docs/phase5_2_dataset_manifest.csv#source_video_id_candidate",
                                "human_reviewed_evidence_reference": "",
                                "verification_status": "unverified",
                                "review_decision": "pending",
                                "reviewer_id": "",
                                "reviewer_role": "",
                                "review_timestamp": "",
                                "reviewer_notes": "",
                                "approval_status": "pending",
                                "review_history_json": "[]",
                            }
                        )
                        media_count += 1

        with targets["license_registry"].open("x", encoding="utf-8", newline="") as output:
            created.append(targets["license_registry"])
            writer = csv.DictWriter(output, fieldnames=LICENSE_FIELDS, lineterminator="\n")
            writer.writeheader()
            for candidate in license_candidates:
                writer.writerow(_license_row(candidate))

        with targets["duplicate_registry"].open("x", encoding="utf-8", newline="") as output:
            created.append(targets["duplicate_registry"])
            writer = csv.DictWriter(
                output, fieldnames=DUPLICATE_APPROVAL_FIELDS, lineterminator="\n"
            )
            writer.writeheader()
            for row in correction_rows:
                relative_path = row["relative_path"]
                sample_id = _sample_id(relative_path)
                correction_id = hashlib.sha256(
                    (row["duplicate_group_id"] + "\0" + relative_path).encode("utf-8")
                ).hexdigest()
                writer.writerow(
                    {
                        "correction_id": correction_id,
                        "sample_id": sample_id,
                        "relative_path": relative_path,
                        "duplicate_group_id": row["duplicate_group_id"],
                        "identifier_type": row["identifier_type"],
                        "identifier": row.get("identifier", ""),
                        "duplicate_group_size": row["duplicate_group_size"],
                        "split_candidate": row.get("split_candidate", ""),
                        "class_candidate": row.get("class_candidate", ""),
                        "group_split_candidates": row["group_split_candidates"],
                        "group_class_candidates": row["group_class_candidates"],
                        "phase5_4_proposed_action": row["proposed_action"],
                        "proposed_action": "needs_manual_review",
                        "allowed_actions": "|".join(sorted(CORRECTION_ACTIONS)),
                        "review_decision": "pending",
                        "reviewer_id": "",
                        "reviewer_role": "",
                        "review_timestamp": "",
                        "reviewer_notes": "",
                        "human_reviewed_evidence_reference": "",
                        "approval_status": "pending",
                        "approval_reviewer_id": "",
                        "approval_reviewer_role": "",
                        "approval_timestamp": "",
                        "approved_action": "",
                        "approval_evidence_reference": "",
                        "change_authorized": "false",
                        "review_history_json": "[]",
                    }
                )
    except (OSError, csv.Error, ValueError, KeyError, TypeError):
        for created_path in created:
            try:
                created_path.unlink()
            except FileNotFoundError:
                pass
        raise

    readiness = evaluate_training_readiness(current_readiness_evidence())
    return {
        "media_review_records": media_count,
        "priority_counts": {
            PRIORITY_NAMES[rank]: queue_counts[rank] for rank in sorted(PRIORITY_NAMES)
        },
        "automatically_detected_risk_counts": dict(sorted(risk_counts.items())),
        "candidate_label_counts": dict(sorted(label_counts.items())),
        "directory_split_candidate_counts": dict(sorted(split_candidate_counts.items())),
        "source_provenance_review_records": media_count,
        "distinct_filename_candidates": len(filename_candidates),
        "samples_without_filename_candidate": samples_without_filename_candidate,
        "license_candidate_records": len(license_candidates),
        "duplicate_approval_records": len(correction_rows),
        "all_review_decisions_pending": True,
        "all_correction_approvals_pending": True,
        "source_data_modified": False,
        "readiness_decision": readiness["decision"],
        "outputs": {key: str(path) for key, path in targets.items()},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build non-destructive Phase 5.5 human-review registries."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--corrections", required=True, type=Path)
    parser.add_argument("--evidence-registry", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    arguments = parser.parse_args(argv)
    summary = generate_approval_registries(
        arguments.manifest,
        arguments.corrections,
        arguments.evidence_registry,
        arguments.output_dir,
        protected_roots=[arguments.dataset_root],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
