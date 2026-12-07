"""Read-only inventory, provenance review, and readiness checks for local data."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import stat as stat_module
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOL_VERSION = "1.0"
MANIFEST_SCHEMA_VERSION = 1
LFS_POINTER_LIMIT = 4096
OUTPUT_FILENAMES = (
    "dataset_manifest.json",
    "duplicate_report.json",
    "review_list.json",
    "readiness_report.json",
)
CSV_OUTPUT_FILENAMES = (
    "dataset_manifest.csv",
    "duplicate_report.csv",
    "review_list.csv",
    "readiness_report.json",
)
MANIFEST_CSV_FIELDS = (
    "relative_path",
    "file_type",
    "dataset_source",
    "source_url",
    "source_status",
    "license_status",
    "verification_status",
    "split",
    "split_status",
    "class",
    "label_status",
    "file_size_bytes",
    "payload_size_bytes",
    "is_symlink",
    "is_regular_file",
    "lfs_pointer_status",
    "lfs_oid",
    "lfs_declared_size_bytes",
    "lfs_object_status",
    "local_payload_available",
    "sha256",
    "sha256_basis",
    "duplicate_group_id",
    "source_video_id",
    "source_video_id_candidate",
    "source_video_id_status",
    "evidence_confidence_notes",
    "annotation_availability",
    "annotation_status",
    "annotation_level",
    "metadata_status",
    "width",
    "height",
    "fps",
    "frame_count",
    "duration_seconds",
    "error",
)
DUPLICATE_CSV_FIELDS = (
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
)
REVIEW_CSV_FIELDS = ("issue", "count", "example_paths", "notes")

IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}
ANNOTATION_EXTENSIONS = {".csv", ".jsonl", ".tsv", ".txt", ".xml", ".yaml", ".yml"}
METADATA_EXTENSIONS = {".json", ".md", ".rst", ".toml", ".yaml", ".yml"}
STRUCTURAL_DIRECTORIES = {
    "annotations",
    "frames",
    "images",
    "metadata",
    "test",
    "test videos",
    "test_videos",
    "testing",
    "train",
    "training",
    "trainval",
    "val",
    "valid",
    "validation",
    "videos",
}
SPLIT_NAMES = {
    "train": "train",
    "training": "train",
    "trainval": "trainval",
    "test": "test",
    "testing": "test",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
}
LFS_VERSION_LINE = b"version https://git-lfs.github.com/spec/v1"
LFS_OID_PATTERN = re.compile(rb"^oid sha256:([0-9a-f]{64})$")
LFS_SIZE_PATTERN = re.compile(rb"^size ([0-9]+)$")
FRAME_SOURCE_PATTERN = re.compile(r"^(?P<source>.+)_x264_(?P<frame>[0-9]+)$", re.IGNORECASE)


class UnsafeLfsObjectPathError(ValueError):
    """A local LFS object path traverses a symlink."""


def parse_lfs_pointer(contents):
    """Return pointer metadata for a valid Git LFS v1 pointer, or None."""
    if not isinstance(contents, bytes) or len(contents) > LFS_POINTER_LIMIT:
        return None
    lines = contents.splitlines()
    if not lines or lines[0].strip() != LFS_VERSION_LINE:
        return None

    oid = None
    size = None
    for line in lines[1:]:
        line = line.strip()
        oid_match = LFS_OID_PATTERN.match(line)
        size_match = LFS_SIZE_PATTERN.match(line)
        if oid_match:
            if oid is not None:
                return None
            oid = oid_match.group(1).decode("ascii")
        elif size_match:
            if size is not None:
                return None
            size = int(size_match.group(1))
        elif line.startswith(b"ext-"):
            continue
        elif line:
            return None

    if oid is None or size is None:
        return None
    return {"oid": oid, "size_bytes": size}


def _looks_like_lfs_pointer(contents):
    lines = contents.splitlines()
    return bool(lines) and lines[0].strip() == LFS_VERSION_LINE


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path, root):
    return path.relative_to(root).as_posix()


def _discover_lfs_object_dir():
    try:
        completed = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--git-common-dir"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    common_dir = Path(completed.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = PROJECT_ROOT / common_dir
    return (common_dir / "lfs" / "objects").resolve()


def _safe_lfs_object_path(lfs_object_dir, oid):
    if lfs_object_dir is None:
        return None
    object_root = Path(lfs_object_dir).resolve()
    object_path = object_root / oid[:2] / oid[2:4] / oid
    for candidate in (object_root, object_root / oid[:2], object_root / oid[:2] / oid[2:4], object_path):
        if candidate.is_symlink():
            raise UnsafeLfsObjectPathError("LFS object path contains a symlink")
    try:
        object_path.resolve().relative_to(object_root)
    except ValueError as error:
        raise UnsafeLfsObjectPathError(
            "LFS object path resolves outside the local object store"
        ) from error
    return object_path


def _file_type(path):
    suffix = path.suffix.casefold()
    name = path.name.casefold()
    path_text = "/".join(part.casefold() for part in path.parts)
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if name in {"readme", "license", "licence", "manifest"} or name.startswith(
        ("readme.", "license.", "licence.")
    ) or any(
        token in name
        for token in ("metadata", "manifest", "source", "split", "license", "licence")
    ):
        return "metadata"
    if any(
        token in path_text
        for token in ("annotation", "ground_truth", "ground-truth", "label")
    ) or suffix in ANNOTATION_EXTENSIONS:
        return "annotation"
    if suffix in METADATA_EXTENSIONS:
        return "metadata"
    return "other"


def _split_candidate(relative_path):
    parts = PurePosixPath(relative_path).parts[:-1]
    candidates = {
        SPLIT_NAMES[part.casefold()]
        for part in parts
        if part.casefold() in SPLIT_NAMES
    }
    if len(candidates) == 1:
        return next(iter(candidates)), "path_candidate"
    if len(candidates) > 1:
        return None, "ambiguous_path"
    return None, "not_detected"


def _directory_label_candidate(path, root):
    parent = path.parent
    if parent == root or parent.name.casefold() in STRUCTURAL_DIRECTORIES:
        return None
    return parent.name


def _source_video_candidate(path, scope):
    relative = path.as_posix()
    expression = scope.get("source_video_id_regex")
    if expression:
        match = re.search(expression, relative)
        if match:
            return match.groupdict().get("source_id")
        return None
    match = FRAME_SOURCE_PATTERN.match(path.stem)
    return match.group("source") if match else None


def _default_review_scope():
    return {
        "source_name": None,
        "source_url": None,
        "source_status": "unverified",
        "source_evidence": None,
        "license_decision": "unverified",
        "license_evidence": None,
        "license_attribution": "unknown",
        "commercial_use": "unknown",
        "redistribution": "unknown",
        "license_purpose": None,
        "license_purpose_authorized": False,
        "labels_status": "unverified",
        "label_evidence": None,
        "annotation_status": "unverified",
        "annotation_level": "unknown",
        "annotation_evidence": None,
        "split_status": "unverified",
        "split_evidence": None,
        "source_video_id_status": "unverified",
        "source_video_id_evidence": None,
        "source_video_id_regex": None,
    }


def validate_review_config(config):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Review configuration must be a JSON object")
    if config.get("schema_version", 1) != 1:
        raise ValueError("Unsupported review configuration schema_version")
    datasets = config.get("datasets", {})
    if not isinstance(datasets, dict):
        raise ValueError("Review configuration datasets must be an object")

    normalized = {}
    for prefix, item in datasets.items():
        if not isinstance(prefix, str) or not isinstance(item, dict):
            raise ValueError("Review configuration entries must map path prefixes to objects")
        if prefix != ".":
            parsed = PurePosixPath(prefix.replace("\\", "/"))
            if parsed.is_absolute() or any(part in ("", ".", "..") for part in parsed.parts):
                raise ValueError("Review configuration prefixes must be safe relative paths")
            prefix = parsed.as_posix().rstrip("/")
        scope = _default_review_scope()
        unknown = set(item) - set(scope)
        if unknown:
            raise ValueError(
                "Unknown review configuration fields for {}: {}".format(
                    prefix, ", ".join(sorted(unknown))
                )
            )
        scope.update(item)
        for field in ("source_status", "labels_status", "split_status", "source_video_id_status"):
            if scope[field] not in {"verified", "unverified"}:
                raise ValueError("{} must be verified or unverified".format(field))
        if scope["annotation_status"] not in {"verified", "unverified", "missing"}:
            raise ValueError("annotation_status must be verified, unverified, or missing")
        if scope["license_decision"] not in {"approved", "restricted", "unverified"}:
            raise ValueError("license_decision must be approved, restricted, or unverified")
        if not isinstance(scope["license_purpose_authorized"], bool):
            raise ValueError("license_purpose_authorized must be a boolean")
        if scope["annotation_level"] not in {"video", "segment", "frame", "unknown"}:
            raise ValueError("annotation_level must be video, segment, frame, or unknown")
        for field in (
            "source_name",
            "source_url",
            "source_evidence",
            "license_evidence",
            "license_attribution",
            "commercial_use",
            "redistribution",
            "license_purpose",
            "label_evidence",
            "annotation_evidence",
            "split_evidence",
            "source_video_id_evidence",
            "source_video_id_regex",
        ):
            value = scope[field]
            if value is not None and not isinstance(value, str):
                raise ValueError("{} must be a string or null".format(field))
        if scope["source_status"] == "verified" and not all(
            scope[field] for field in ("source_name", "source_url", "source_evidence")
        ):
            raise ValueError("Verified source status requires name, URL, and evidence")
        if scope["license_decision"] in {"approved", "restricted"} and not scope["license_evidence"]:
            raise ValueError("Approved or restricted license status requires license_evidence")
        if scope["license_decision"] in {"approved", "restricted"}:
            for field in ("license_attribution", "commercial_use", "redistribution"):
                if not scope[field] or scope[field] == "unknown":
                    raise ValueError(
                        "{} must be documented for an approved or restricted license".format(field)
                    )
        if scope["license_decision"] == "restricted" and scope["license_purpose_authorized"]:
            if not scope["license_purpose"]:
                raise ValueError("Authorized restricted use requires license_purpose")
        if scope["labels_status"] == "verified" and not scope["label_evidence"]:
            raise ValueError("Verified labels require label_evidence")
        if scope["annotation_status"] == "verified":
            if not scope["annotation_evidence"] or scope["annotation_level"] == "unknown":
                raise ValueError("Verified annotations require evidence and a label level")
        if scope["split_status"] == "verified" and not scope["split_evidence"]:
            raise ValueError("Verified split status requires split_evidence")
        if scope["source_video_id_status"] == "verified" and not scope["source_video_id_evidence"]:
            raise ValueError("Verified source-video IDs require source_video_id_evidence")
        if scope["source_video_id_regex"]:
            try:
                compiled = re.compile(scope["source_video_id_regex"])
            except re.error as error:
                raise ValueError("Invalid source_video_id_regex: {}".format(error)) from error
            if "source_id" not in compiled.groupindex:
                raise ValueError("source_video_id_regex must define a named source_id group")
        normalized[prefix] = scope
    return {"schema_version": 1, "datasets": normalized}


def _scope_for_path(relative_path, review_config):
    matches = [
        prefix
        for prefix in review_config["datasets"]
        if prefix == "."
        or relative_path == prefix
        or relative_path.startswith(prefix + "/")
    ]
    if not matches:
        return ".", _default_review_scope()
    prefix = max(matches, key=len)
    return prefix, review_config["datasets"][prefix]


def _media_metadata(path, file_type):
    if file_type == "image":
        try:
            from PIL import Image
        except ImportError:
            return {"status": "unavailable_dependency", "error": "Pillow is not installed"}
        try:
            with Image.open(path) as image:
                metadata = {
                    "status": "ok",
                    "format": image.format,
                    "width": image.width,
                    "height": image.height,
                }
                image.verify()
            return metadata
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            return {"status": "unreadable", "error": str(error)}

    try:
        import cv2
    except ImportError:
        return {"status": "unavailable_dependency", "error": "OpenCV is not installed"}

    capture = None
    try:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            return {"status": "unreadable", "error": "OpenCV could not open the video"}
        width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        valid = all(math.isfinite(value) for value in (width, height, fps, frame_count))
        if not valid or width <= 0 or height <= 0 or frame_count < 0:
            return {"status": "unreadable", "error": "Video metadata is invalid"}
        duration = frame_count / fps if fps > 0 else None
        return {
            "status": "ok",
            "width": int(width),
            "height": int(height),
            "fps": fps if fps > 0 else None,
            "frame_count": int(frame_count),
            "duration_seconds": duration,
        }
    except (OSError, ValueError, cv2.error) as error:
        return {"status": "unreadable", "error": str(error)}
    finally:
        if capture is not None:
            capture.release()


def _iter_tree(root, scan_errors):
    directories = []
    files = []

    def onerror(error):
        scan_errors.append(
            {
                "path": str(getattr(error, "filename", "") or ""),
                "error": str(error),
            }
        )

    for current, dirnames, filenames in os.walk(
        str(root),
        topdown=True,
        followlinks=False,
        onerror=onerror,
    ):
        current_path = Path(current)
        dirnames.sort(key=lambda value: (value.casefold(), value))
        filenames.sort(key=lambda value: (value.casefold(), value))
        retained_dirs = []
        for name in dirnames:
            path = current_path / name
            relative = _relative_path(path, root)
            try:
                is_symlink = path.is_symlink()
            except OSError as error:
                scan_errors.append({"path": relative, "error": str(error)})
                is_symlink = True
            directories.append({"path": relative, "is_symlink": is_symlink})
            if not is_symlink:
                retained_dirs.append(name)
        dirnames[:] = retained_dirs
        for name in filenames:
            files.append(current_path / name)
    return directories, files


def _iter_dataset_files(root, scan_errors, inventory):
    def onerror(error):
        scan_errors.append(
            {
                "path": str(getattr(error, "filename", "") or ""),
                "error": str(error),
            }
        )

    for current, dirnames, filenames in os.walk(
        str(root),
        topdown=True,
        followlinks=False,
        onerror=onerror,
    ):
        current_path = Path(current)
        dirnames.sort(key=lambda value: (value.casefold(), value))
        filenames.sort(key=lambda value: (value.casefold(), value))
        original_dirnames = list(dirnames)
        if not original_dirnames and not filenames:
            relative_empty = "" if current_path == root else _relative_path(current_path, root)
            inventory["empty_directories"].append(relative_empty)
        retained_dirs = []
        for name in original_dirnames:
            path = current_path / name
            relative = _relative_path(path, root)
            try:
                is_symlink = path.is_symlink()
            except OSError as error:
                scan_errors.append({"path": relative, "error": str(error)})
                is_symlink = True
            inventory["directory_count"] += 1
            inventory["total_path_count"] += 1
            if is_symlink:
                inventory["symlink_directory_count"] += 1
            else:
                inventory["regular_directory_count"] += 1
                retained_dirs.append(name)
                split = SPLIT_NAMES.get(path.name.casefold()) if path.parent == root else None
                if split:
                    inventory["present_split_roots"].add(split)
        dirnames[:] = retained_dirs
        for name in filenames:
            yield current_path / name


def _inventory_file(path, root, lfs_object_dir, review_config, lfs_hash_cache):
    relative_path = _relative_path(path, root)
    path_type = _file_type(PurePosixPath(relative_path))
    scope_prefix, scope = _scope_for_path(relative_path, review_config)
    record = {
        "path": relative_path,
        "file_type": path_type,
        "extension": path.suffix.casefold(),
        "size_bytes": None,
        "payload_size_bytes": None,
        "content_state": "unreadable",
        "is_symlink": False,
        "is_regular_file": False,
        "lfs_pointer_status": "not_checked",
        "sha256": None,
        "sha256_basis": None,
        "lfs_oid": None,
        "lfs_object_status": "not_applicable",
        "lfs_object_hash_verified": None,
        "dataset_source": scope["source_name"] if scope["source_status"] == "verified" else None,
        "source_url": scope["source_url"] if scope["source_status"] == "verified" else None,
        "source_status": scope["source_status"],
        "review_scope": scope_prefix,
        "split": None,
        "split_candidate": None,
        "split_status": "unverified",
        "existing_directory_label": _directory_label_candidate(path, root),
        "label": None,
        "label_status": scope["labels_status"],
        "annotation_availability": "not_applicable",
        "annotation_files": [],
        "annotation_status": scope["annotation_status"],
        "annotation_level": scope["annotation_level"],
        "source_video_id": None,
        "source_video_id_candidate": None,
        "source_video_id_status": scope["source_video_id_status"],
        "license_decision": scope["license_decision"],
        "license_evidence": scope["license_evidence"],
        "license_attribution": scope["license_attribution"],
        "commercial_use": scope["commercial_use"],
        "redistribution": scope["redistribution"],
        "license_purpose": scope["license_purpose"],
        "license_purpose_authorized": scope["license_purpose_authorized"],
        "metadata": {"status": "not_applicable"},
        "error": None,
        "verification_status": "unverified",
    }

    if record["existing_directory_label"] is not None and scope["labels_status"] == "verified":
        record["label"] = record["existing_directory_label"]

    split_candidate, split_detection = _split_candidate(relative_path)
    record["split_candidate"] = split_candidate
    if split_candidate is not None:
        record["split"] = split_candidate
        record["split_status"] = (
            "verified" if scope["split_status"] == "verified" else "path_candidate"
        )
    elif split_detection == "ambiguous_path":
        record["split_status"] = "ambiguous_path"

    source_path = PurePosixPath(relative_path)
    source_candidate = _source_video_candidate(source_path, scope)
    record["source_video_id_candidate"] = source_candidate
    if source_candidate is not None and scope["source_video_id_status"] == "verified":
        record["source_video_id"] = source_candidate

    try:
        stat = path.lstat()
        if stat_module.S_ISLNK(stat.st_mode):
            record["is_symlink"] = True
            record["content_state"] = "symlink_skipped"
            record["lfs_pointer_status"] = "not_applicable"
            record["error"] = "Symlink targets are not read by the audit"
            record["size_bytes"] = stat.st_size
            return record
        if not stat_module.S_ISREG(stat.st_mode):
            record["content_state"] = "non_regular_file"
            record["lfs_pointer_status"] = "not_applicable"
            record["size_bytes"] = stat.st_size
            record["error"] = "Non-regular filesystem entry was not read"
            return record
        record["is_regular_file"] = True
        record["size_bytes"] = stat.st_size
        with path.open("rb") as file_obj:
            header = file_obj.read(LFS_POINTER_LIMIT + 1)
        pointer = parse_lfs_pointer(header)
        if pointer is not None:
            record["content_state"] = "lfs_pointer"
            record["lfs_pointer_status"] = "valid"
            record["lfs_oid"] = pointer["oid"]
            record["payload_size_bytes"] = pointer["size_bytes"]
            try:
                object_path = _safe_lfs_object_path(lfs_object_dir, pointer["oid"])
            except UnsafeLfsObjectPathError:
                record["lfs_object_status"] = "unsafe_symlink"
                object_path = None
            if object_path is None:
                if record["lfs_object_status"] != "unsafe_symlink":
                    record["lfs_object_status"] = "store_unavailable"
                payload_path = None
            else:
                try:
                    if object_path.is_symlink():
                        record["lfs_object_status"] = "unsafe_symlink"
                        payload_path = None
                    elif not object_path.exists():
                        record["lfs_object_status"] = "missing"
                        payload_path = None
                    elif not object_path.is_file():
                        record["lfs_object_status"] = "not_a_file"
                        payload_path = None
                    else:
                        object_stat = object_path.stat()
                        if object_stat.st_size != pointer["size_bytes"]:
                            record["lfs_object_status"] = "size_mismatch"
                            payload_path = None
                        else:
                            record["lfs_object_status"] = "present_size_matches"
                            payload_path = object_path
                except FileNotFoundError:
                    record["lfs_object_status"] = "missing"
                    payload_path = None
                except OSError as error:
                    record["lfs_object_status"] = "unreadable"
                    record["error"] = str(error)
                    payload_path = None
            if payload_path is not None and path_type in {"image", "video"}:
                try:
                    object_hash = lfs_hash_cache.get(pointer["oid"])
                    if object_hash is None:
                        object_hash = _sha256_file(payload_path)
                        lfs_hash_cache[pointer["oid"]] = object_hash
                    if object_hash != pointer["oid"]:
                        record["lfs_object_status"] = "hash_mismatch"
                        record["lfs_object_hash_verified"] = False
                        record["sha256"] = object_hash
                        record["sha256_basis"] = "cached_lfs_payload_bytes"
                        record["error"] = "Cached LFS payload SHA-256 does not match its OID"
                    else:
                        record["lfs_object_status"] = "present_and_hash_verified"
                        record["lfs_object_hash_verified"] = True
                        record["sha256"] = object_hash
                        record["sha256_basis"] = "cached_lfs_payload_bytes"
                        record["metadata"] = _media_metadata(payload_path, path_type)
                except OSError as error:
                    record["lfs_object_status"] = "unreadable"
                    record["error"] = str(error)
        elif _looks_like_lfs_pointer(header):
            record["content_state"] = "malformed_lfs_pointer"
            record["lfs_pointer_status"] = "malformed"
            record["lfs_object_status"] = "malformed_pointer"
            record["error"] = "LFS pointer header is present but its fields are invalid"
            if path_type in {"image", "video"}:
                record["metadata"] = {"status": "unreadable", "error": record["error"]}
        else:
            record["content_state"] = "hydrated"
            record["lfs_pointer_status"] = "not_lfs_pointer"
            record["payload_size_bytes"] = stat.st_size
            record["sha256"] = _sha256_file(path)
            record["sha256_basis"] = "file_bytes"
            if path_type in {"image", "video"}:
                record["metadata"] = _media_metadata(path, path_type)
    except OSError as error:
        record["error"] = str(error)
        if record["lfs_pointer_status"] == "not_checked":
            record["lfs_pointer_status"] = "unreadable"
    license_cleared = record["license_decision"] == "approved" or (
        record["license_decision"] == "restricted"
        and record["license_purpose_authorized"]
        and bool(record["license_purpose"])
    )
    if record["label"] is not None and record["source_status"] == "verified":
        if record["split_status"] == "verified" and record["source_video_id"] is not None:
            if (
                record["annotation_status"] == "verified"
                and license_cleared
            ):
                record["verification_status"] = "verified"
    return record


def _associate_annotations(records):
    sidecars = defaultdict(list)
    annotation_paths = []
    for record in records:
        if record["file_type"] == "annotation":
            path = PurePosixPath(record["path"])
            sidecars[(str(path.parent), path.stem.casefold())].append(record["path"])
            annotation_paths.append(record["path"])
    for record in records:
        if record["file_type"] not in {"image", "video"}:
            continue
        path = PurePosixPath(record["path"])
        matched = sorted(sidecars.get((str(path.parent), path.stem.casefold()), []))
        record["annotation_files"] = matched
        record["annotation_availability"] = (
            "matched_sibling" if matched else "not_detected"
        )
    return sorted(annotation_paths, key=lambda value: (value.casefold(), value))


def _duplicate_report(records):
    hashes = defaultdict(list)
    for record in records:
        digest = record["sha256"] or record["lfs_oid"]
        if record["file_type"] not in {"image", "video"} or not digest:
            continue
        hashes[digest].append(record)

    duplicate_groups = []
    for digest, items in hashes.items():
        if len(items) < 2:
            continue
        paths = sorted(item["path"] for item in items)
        labels = sorted(
            {item["existing_directory_label"] for item in items if item["existing_directory_label"]}
        )
        splits = sorted({item["split_candidate"] for item in items if item["split_candidate"]})
        duplicate_groups.append(
            {
                "hash": digest,
                "hash_basis": (
                    "lfs_oid"
                    if all(
                        item["sha256"] is None and item["lfs_oid"] == digest
                        for item in items
                    )
                    else "sha256"
                ),
                "duplicate_count": len(items),
                "paths": paths,
                "directory_label_candidates": labels,
                "split_candidates": splits,
                "cross_class": len(labels) > 1,
                "cross_split": len(splits) > 1,
                "verification": "confirmed_exact_content_identifier",
            }
        )
    duplicate_groups.sort(key=lambda item: (-item["duplicate_count"], item["hash"]))

    sources = defaultdict(list)
    for record in records:
        candidate = record["source_video_id"] or record["source_video_id_candidate"]
        if record["file_type"] in {"image", "video"} and candidate:
            sources[candidate].append(record)
    source_overlaps = []
    for candidate, items in sources.items():
        splits = sorted({item["split_candidate"] for item in items if item["split_candidate"]})
        if len(splits) < 2:
            continue
        verified = all(item["source_video_id_status"] == "verified" for item in items)
        source_overlaps.append(
            {
                "source_video_id": candidate if verified else None,
                "filename_candidate": None if verified else candidate,
                "split_candidates": splits,
                "paths": sorted(item["path"] for item in items),
                "verification": "confirmed_source_id" if verified else "filename_suspected",
            }
        )
    source_overlaps.sort(
        key=lambda item: (
            item["verification"],
            item["source_video_id"] or item["filename_candidate"] or "",
        )
    )
    return {
        "duplicate_groups": duplicate_groups,
        "source_video_split_overlaps": source_overlaps,
        "duplicate_lfs_oid_group_count": sum(
            item["hash_basis"] == "lfs_oid" for item in duplicate_groups
        ),
        "duplicate_sha256_group_count": sum(
            item["hash_basis"] == "sha256" for item in duplicate_groups
        ),
        "cross_split_duplicate_group_count": sum(
            item["cross_split"] for item in duplicate_groups
        ),
        "cross_class_duplicate_group_count": sum(
            item["cross_class"] for item in duplicate_groups
        ),
    }


def _readiness_report(records, duplicate_report, review_config):
    media = [record for record in records if record["file_type"] in {"image", "video"}]
    scopes = {}
    for record in media:
        scopes[record["review_scope"]] = review_config["datasets"].get(
            record["review_scope"], _default_review_scope()
        )

    blockers = []
    def add_blocker(code, message, paths=None):
        blockers.append(
            {
                "code": code,
                "message": message,
                "example_paths": sorted(set(paths or []))[:10],
            }
        )

    if not media:
        add_blocker("no_media_files", "No image or video files were found.")

    missing_objects = [
        record["path"]
        for record in media
        if record["content_state"] == "lfs_pointer"
        and record["lfs_object_status"]
        not in {"present_size_matches", "present_and_hash_verified"}
    ]
    if missing_objects:
        add_blocker(
            "lfs_payload_unavailable",
            "One or more LFS payloads are missing, unavailable, or have a size mismatch.",
            missing_objects,
        )

    quality_unverified_media = [
        record["path"]
        for record in media
        if record["error"]
        or (
            record["content_state"] != "lfs_pointer"
            or record["lfs_object_status"]
            in {"present_size_matches", "present_and_hash_verified"}
        )
        and record["metadata"].get("status") != "ok"
    ]
    if quality_unverified_media:
        add_blocker(
            "media_quality_unverified",
            "One or more available media payloads could not be read or inspected for metadata.",
            quality_unverified_media,
        )

    license_blockers = []
    for prefix, scope in scopes.items():
        permitted = scope["license_decision"] == "approved" or (
            scope["license_decision"] == "restricted"
            and scope["license_purpose_authorized"]
            and bool(scope["license_purpose"])
        )
        if not permitted:
            license_blockers.append(prefix)
    if license_blockers:
        add_blocker(
            "license_not_cleared",
            "Dataset license is unverified or restricted use is not authorized for a documented purpose.",
            license_blockers,
        )

    unverified_label_paths = [
        record["path"]
        for record in media
        if record["label_status"] != "verified" or record["label"] is None
    ]
    unverified_annotation_paths = [
        record["path"]
        for record in media
        if record["annotation_status"] != "verified"
        or record["annotation_level"] == "unknown"
    ]
    if unverified_label_paths or unverified_annotation_paths:
        add_blocker(
            "labels_or_annotations_unverified",
            "Labels or their annotation level have not been verified.",
            unverified_label_paths + unverified_annotation_paths,
        )

    cross_class_groups = [
        group for group in duplicate_report["duplicate_groups"] if group["cross_class"]
    ]
    if cross_class_groups:
        add_blocker(
            "duplicate_payloads_across_labels",
            "Exact duplicate payloads occur under different directory labels.",
            [path for group in cross_class_groups for path in group["paths"]],
        )

    leakage_groups = [
        group for group in duplicate_report["duplicate_groups"] if group["cross_split"]
    ]
    source_overlaps = duplicate_report["source_video_split_overlaps"]
    if leakage_groups or source_overlaps:
        add_blocker(
            "possible_or_confirmed_split_leakage",
            "Exact duplicate payloads or source-video identifiers span split candidates.",
            [
                path
                for group in leakage_groups
                for path in group["paths"]
            ]
            + [path for item in source_overlaps for path in item["paths"]],
        )

    unverified_sources = [
        record["path"] for record in media if record["source_status"] != "verified"
    ]
    if unverified_sources:
        add_blocker(
            "source_provenance_unverified",
            "Dataset source provenance is not verified.",
            unverified_sources,
        )

    unverified_split_paths = [
        record["path"]
        for record in media
        if record["split_status"] != "verified" or record["split"] is None
    ]
    unverified_source_ids = [
        record["path"]
        for record in media
        if record["source_video_id_status"] != "verified"
        or record["source_video_id"] is None
    ]
    if unverified_split_paths or unverified_source_ids:
        add_blocker(
            "source_group_split_unverified",
            "Verified split assignments and source-video IDs are required for leakage-safe evaluation.",
            unverified_split_paths + unverified_source_ids,
        )

    groups_by_label_split = defaultdict(set)
    for record in media:
        if (
            record["label_status"] == "verified"
            and record["split_status"] == "verified"
            and record["source_video_id_status"] == "verified"
            and record["label"] is not None
            and record["source_video_id"] is not None
            and record["split"] in {"train", "validation", "test"}
        ):
            groups_by_label_split[(record["label"], record["split"])].add(
                record["source_video_id"]
            )
    labels = sorted({record["label"] for record in media if record["label"] is not None})
    group_counts = {
        label: {
            split: len(groups_by_label_split.get((label, split), set()))
            for split in ("train", "validation", "test")
        }
        for label in labels
    }
    insufficient = [
        label
        for label, counts in group_counts.items()
        if any(counts[split] < 1 for split in ("train", "validation", "test"))
    ]
    if labels and insufficient:
        add_blocker(
            "not_enough_independent_groups_for_three_way_split",
            "At least one independently sourced group per label and split is needed for a mechanical three-way split; this is not a statistical adequacy threshold.",
            insufficient,
        )

    if not media:
        status = "NOT_READY"
    elif license_blockers:
        status = "BLOCKED_BY_LICENSE"
    elif unverified_label_paths or unverified_annotation_paths or cross_class_groups:
        status = "BLOCKED_BY_LABELS"
    elif leakage_groups or source_overlaps:
        status = "BLOCKED_BY_SPLIT_LEAKAGE"
    elif blockers:
        status = "NOT_READY"
    else:
        status = "READY_FOR_REVIEW"

    return {
        "schema_version": 1,
        "status": status,
        "media_file_count": len(media),
        "verified_source_groups_by_label_and_split": group_counts,
        "mechanical_three_way_split_possible": bool(labels) and not insufficient,
        "statistical_sample_size_threshold": "not_set; human review required",
        "automatic_training": False,
        "blockers": blockers,
    }


def _review_list(records, scan_errors, duplicate_report, review_config):
    items = []

    def add(issue, message, paths=None, details=None):
        normalized_paths = sorted(set(paths or []))
        item = {
            "issue": issue,
            "message": message,
            "affected_path_count": len(normalized_paths),
            "example_paths": normalized_paths[:10],
        }
        if details:
            item["details"] = details
        items.append(item)

    media = [record for record in records if record["file_type"] in {"image", "video"}]
    scope_paths = defaultdict(list)
    for record in media:
        scope_paths[record["review_scope"]].append(record["path"])
    for prefix, paths in sorted(scope_paths.items()):
        scope = review_config["datasets"].get(prefix, _default_review_scope())
        if scope["source_status"] != "verified":
            add("missing_source_attribution", "Source provenance is not verified.", paths, {"scope": prefix})
        if scope["license_decision"] != "approved":
            add(
                "unresolved_license",
                "License decision is not approved; restricted/unverified licenses require human review.",
                paths,
                {"scope": prefix, "decision": scope["license_decision"]},
            )
        if scope["labels_status"] != "verified":
            add("unverified_labels", "Directory labels have not been verified as ground truth.", paths, {"scope": prefix})
        if scope["annotation_status"] != "verified":
            add("annotations_not_verified", "Annotation availability or label level is unresolved.", paths, {"scope": prefix})

    missing_lfs = [
        record
        for record in media
        if record["content_state"] == "lfs_pointer"
        and record["lfs_object_status"]
        not in {"present_size_matches", "present_and_hash_verified"}
    ]
    if missing_lfs:
        add(
            "missing_or_unavailable_lfs_payload",
            "LFS object is missing, unavailable, or does not match the pointer's declared size.",
            [record["path"] for record in missing_lfs],
            {"statuses": dict(Counter(record["lfs_object_status"] for record in missing_lfs))},
        )

    unverified_labels = defaultdict(list)
    for record in media:
        if record["label_status"] != "verified" or record["label"] is None:
            unverified_labels[
                (record["review_scope"], record["existing_directory_label"] or "<no directory label>")
            ].append(record["path"])
    for (prefix, label), paths in sorted(unverified_labels.items()):
        add(
            "unverified_directory_label",
            "Directory name is retained only as a candidate label.",
            paths,
            {"scope": prefix, "directory_label_candidate": label},
        )

    missing_annotations = [
        record["path"]
        for record in media
        if record["annotation_availability"] == "not_detected"
        and record["annotation_status"] != "verified"
    ]
    if missing_annotations:
        add(
            "annotation_not_detected",
            "No same-stem sibling annotation file was detected; this does not prove that no external or video-level annotation exists.",
            missing_annotations,
        )

    unclear_split = [
        record["path"]
        for record in media
        if record["split_status"] != "verified" or record["split"] is None
    ]
    if unclear_split:
        add(
            "unclear_train_test_assignment",
            "Split is absent, ambiguous, or only inferred from a directory name.",
            unclear_split,
        )

    source_candidates = [
        record["path"]
        for record in media
        if record["source_video_id_status"] != "verified"
        or record["source_video_id"] is None
    ]
    if source_candidates:
        add(
            "unverified_source_video_identifiers",
            "Source-video IDs are absent or filename-derived candidates only.",
            source_candidates,
        )

    for group in duplicate_report["duplicate_groups"]:
        if group["cross_split"] or group["cross_class"]:
            reasons = []
            if group["cross_split"]:
                reasons.append("cross_split")
            if group["cross_class"]:
                reasons.append("cross_class")
            add(
                "possible_or_confirmed_duplicate_leakage",
                "Exact content identifiers repeat across splits and/or directory labels.",
                group["paths"],
                {
                    "hash": group["hash"],
                    "hash_basis": group["hash_basis"],
                    "verification": group["verification"],
                    "reasons": reasons,
                },
            )
    for overlap in duplicate_report["source_video_split_overlaps"]:
        add(
            "possible_source_video_split_overlap",
            "A filename-derived source candidate or verified source ID appears in multiple split candidates.",
            overlap["paths"],
            {
                "verification": overlap["verification"],
                "filename_candidate": overlap["filename_candidate"],
                "source_video_id": overlap["source_video_id"],
                "split_candidates": overlap["split_candidates"],
            },
        )

    unreadable = [
        record
        for record in records
        if record["error"]
        or record["metadata"].get("status") in {"unreadable", "unavailable_dependency"}
    ]
    if unreadable:
        add(
            "inaccessible_or_unreadable_files",
            "Files could not be read or media metadata could not be parsed.",
            [record["path"] for record in unreadable],
            {
                "examples": [
                    {"path": record["path"], "error": record["error"] or record["metadata"].get("error")}
                    for record in unreadable[:10]
                ]
            },
        )
    if scan_errors:
        add(
            "directory_scan_errors",
            "One or more directories could not be completely inventoried.",
            [error["path"] for error in scan_errors],
            {"errors": scan_errors[:10]},
        )
    return {"schema_version": 1, "items": items}


def _find_empty_directories(records, directories):
    nonempty = set()
    for record in records:
        parent = PurePosixPath(record["path"]).parent
        while parent != PurePosixPath("."):
            nonempty.add(parent.as_posix())
            parent = parent.parent
    for directory in directories:
        if directory["is_symlink"]:
            continue
        path = PurePosixPath(directory["path"])
        parent = path.parent
        while parent != PurePosixPath("."):
            nonempty.add(parent.as_posix())
            parent = parent.parent
    empty = [
        directory["path"]
        for directory in directories
        if not directory["is_symlink"] and directory["path"] not in nonempty
    ]
    if not records and not directories:
        empty.append("")
    return sorted(empty, key=lambda value: (value.casefold(), value))


def _missing_split_roots(directories):
    expected = {"train", "validation", "test"}
    present = set()
    for directory in directories:
        if directory["is_symlink"]:
            continue
        path = PurePosixPath(directory["path"])
        if len(path.parts) == 1 and path.name.casefold() in SPLIT_NAMES:
            present.add(SPLIT_NAMES[path.name.casefold()])
    return sorted(expected - present)


def audit_dataset(root, lfs_object_dir=None, review_config=None):
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise ValueError("Dataset root does not exist: {}".format(root))
    if not root.is_dir():
        raise ValueError("Dataset root is not a directory: {}".format(root))
    config = validate_review_config(review_config)
    lfs_root = (
        Path(lfs_object_dir).expanduser().resolve()
        if lfs_object_dir is not None
        else _discover_lfs_object_dir()
    )
    scan_errors = []
    directories, file_paths = _iter_tree(root, scan_errors)
    lfs_hash_cache = {}
    records = [
        _inventory_file(path, root, lfs_root, config, lfs_hash_cache)
        for path in file_paths
    ]
    records.sort(key=lambda record: (record["path"].casefold(), record["path"]))
    annotation_files = _associate_annotations(records)
    duplicates = _duplicate_report(records)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "root_name": root.name,
        "file_count": len(records),
        "directory_count": len(directories),
        "regular_directory_count": sum(
            not directory["is_symlink"] for directory in directories
        ),
        "symlink_directory_count": sum(
            directory["is_symlink"] for directory in directories
        ),
        "directories": sorted(
            directories,
            key=lambda item: (item["path"].casefold(), item["path"]),
        ),
        "annotation_candidates": annotation_files,
        "file_type_counts": dict(
            sorted(Counter(record["file_type"] for record in records).items())
        ),
        "extension_counts": dict(
            sorted(Counter(record["extension"] or "<none>" for record in records).items())
        ),
        "directory_label_candidate_counts": dict(
            sorted(
                Counter(
                    record["existing_directory_label"] or "<none>"
                    for record in records
                    if record["file_type"] in {"image", "video"}
                ).items()
            )
        ),
        "split_candidate_counts": dict(
            sorted(
                Counter(
                    record["split_candidate"] or "<unknown>"
                    for record in records
                    if record["file_type"] in {"image", "video"}
                ).items()
            )
        ),
        "content_state_counts": dict(
            sorted(Counter(record["content_state"] for record in records).items())
        ),
        "lfs_pointer_status_counts": dict(
            sorted(Counter(record["lfs_pointer_status"] for record in records).items())
        ),
        "regular_file_count": sum(record["is_regular_file"] for record in records),
        "symlink_file_count": sum(record["is_symlink"] for record in records),
        "special_file_count": sum(
            not record["is_regular_file"] and not record["is_symlink"]
            for record in records
        ),
        "total_path_count": len(records) + len(directories),
        "empty_directories": _find_empty_directories(records, directories),
        "expected_split_roots": ["train", "validation", "test"],
        "missing_expected_split_roots": _missing_split_roots(directories),
        "files": records,
        "scan_errors": scan_errors,
    }
    readiness = _readiness_report(records, duplicates, config)
    review = _review_list(records, scan_errors, duplicates, config)
    return {
        "manifest": manifest,
        "duplicates": duplicates,
        "review": review,
        "readiness": readiness,
    }


def _ensure_output_outside_project(output_dir, root):
    output_dir = Path(output_dir).expanduser().resolve()
    protected_roots = [PROJECT_ROOT.resolve(), Path(root).expanduser().resolve()]
    for protected in protected_roots:
        try:
            output_dir.relative_to(protected)
        except ValueError:
            continue
        raise ValueError(
            "Audit outputs must be outside the project and dataset roots: {}".format(output_dir)
        )
    return output_dir


def write_audit_outputs(results, output_dir, root):
    output_dir = _ensure_output_outside_project(output_dir, root)
    targets = [output_dir / name for name in OUTPUT_FILENAMES]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing audit outputs; choose a new output directory: {}".format(
                ", ".join(existing)
            )
        )

    payloads = (
        results["manifest"],
        results["duplicates"],
        results["review"],
        results["readiness"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths = []
    try:
        for target, payload in zip(targets, payloads):
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=target.name + ".",
                suffix=".tmp",
                dir=str(output_dir),
            )
            temporary_paths.append(Path(temporary_name))
            with os.fdopen(descriptor, "w", encoding="utf-8") as file_obj:
                json.dump(payload, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
                file_obj.write("\n")
        for temporary, target in zip(temporary_paths, targets):
            os.replace(str(temporary), str(target))
    except OSError:
        for temporary in temporary_paths:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return {key: str(value) for key, value in zip(
        ("manifest", "duplicates", "review", "readiness"), targets
    )}


def audit_dataset_to_csv(root, output_dir, lfs_object_dir=None, review_config=None):
    """Audit a large tree with bounded per-file memory and write CSV reports."""
    root = Path(root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError("Dataset root must be an existing directory: {}".format(root))
    config = validate_review_config(review_config)
    lfs_root = (
        Path(lfs_object_dir).expanduser().resolve()
        if lfs_object_dir is not None
        else _discover_lfs_object_dir()
    )
    output_dir = _ensure_output_outside_project(output_dir, root)
    targets = [output_dir / name for name in CSV_OUTPUT_FILENAMES]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing audit outputs; choose a new output directory: {}".format(
                ", ".join(existing)
            )
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    scan_errors = []
    annotation_keys = set()
    inventory = {
        "directory_count": 0,
        "regular_directory_count": 0,
        "symlink_directory_count": 0,
        "total_path_count": 0,
        "empty_directories": [],
        "present_split_roots": set(),
    }
    counters = {
        "file_types": Counter(),
        "extensions": Counter(),
        "class_candidates": Counter(),
        "split_candidates": Counter(),
        "content_states": Counter(),
        "pointer_statuses": Counter(),
        "lfs_object_statuses": Counter(),
        "metadata_statuses": Counter(),
        "sizes": {"min": None, "max": None},
    }
    review = {}
    duplicate_index = {}
    source_index = {}
    verified_source_groups = defaultdict(set)
    review_scopes = {}
    lfs_hash_cache = {}
    stats = {
        "file_count": 0,
        "regular_file_count": 0,
        "symlink_file_count": 0,
        "special_file_count": 0,
        "media_file_count": 0,
        "image_count": 0,
        "video_count": 0,
        "annotation_file_count": 0,
        "metadata_file_count": 0,
        "valid_lfs_pointer_count": 0,
        "malformed_lfs_pointer_count": 0,
        "locally_available_lfs_payload_count": 0,
        "missing_or_unavailable_lfs_payload_count": 0,
        "accessible_media_payload_count": 0,
        "readable_media_metadata_count": 0,
        "unreadable_media_count": 0,
        "missing_verified_label": False,
    }
    temp_paths = []
    try:
        manifest_fd, manifest_temp_name = tempfile.mkstemp(
            prefix="dataset_manifest.",
            suffix=".csv.tmp",
            dir=str(output_dir),
        )
        temp_manifest = Path(manifest_temp_name)
        temp_paths.append(temp_manifest)
        with os.fdopen(manifest_fd, "w", encoding="utf-8-sig", newline="") as file_obj:
            writer = csv.DictWriter(file_obj, fieldnames=MANIFEST_CSV_FIELDS)
            writer.writeheader()
            for path in _iter_dataset_files(root, scan_errors, inventory):
                record = _inventory_file(
                    path, root, lfs_root, config, lfs_hash_cache
                )
                stats["file_count"] += 1
                inventory["total_path_count"] += 1
                if record["is_symlink"]:
                    stats["symlink_file_count"] += 1
                elif record["is_regular_file"]:
                    stats["regular_file_count"] += 1
                else:
                    stats["special_file_count"] += 1
                file_type = record["file_type"]
                counters["file_types"][file_type] += 1
                counters["extensions"][record["extension"] or "<none>"] += 1
                counters["content_states"][record["content_state"]] += 1
                counters["pointer_statuses"][record["lfs_pointer_status"]] += 1
                counters["lfs_object_statuses"][record["lfs_object_status"]] += 1
                if record["size_bytes"] is not None:
                    current_min = counters["sizes"]["min"]
                    current_max = counters["sizes"]["max"]
                    counters["sizes"]["min"] = (
                        record["size_bytes"]
                        if current_min is None
                        else min(current_min, record["size_bytes"])
                    )
                    counters["sizes"]["max"] = (
                        record["size_bytes"]
                        if current_max is None
                        else max(current_max, record["size_bytes"])
                    )

                if record["lfs_pointer_status"] == "valid":
                    stats["valid_lfs_pointer_count"] += 1
                    if record["lfs_object_status"] in {
                        "present_size_matches",
                        "present_and_hash_verified",
                    }:
                        stats["locally_available_lfs_payload_count"] += 1
                    else:
                        stats["missing_or_unavailable_lfs_payload_count"] += 1
                elif record["lfs_pointer_status"] == "malformed":
                    stats["malformed_lfs_pointer_count"] += 1

                media = file_type in {"image", "video"}
                if media:
                    stats["media_file_count"] += 1
                    stats["image_count"] += file_type == "image"
                    stats["video_count"] += file_type == "video"
                    class_name = record["existing_directory_label"]
                    counters["class_candidates"][class_name or "<none>"] += 1
                    if record["label_status"] != "verified" or record["label"] is None:
                        stats["missing_verified_label"] = True
                    split_name = record["split_candidate"]
                    counters["split_candidates"][split_name or "<unknown>"] += 1
                    scope = config["datasets"].get(
                        record["review_scope"], _default_review_scope()
                    )
                    review_scopes[record["review_scope"]] = scope
                    if record["sha256"] is not None:
                        stats["accessible_media_payload_count"] += 1
                    metadata_status = record["metadata"].get("status", "not_applicable")
                    counters["metadata_statuses"][metadata_status] += 1
                    if metadata_status == "ok":
                        stats["readable_media_metadata_count"] += 1
                    elif (
                        record["error"]
                        or metadata_status in {"unreadable", "unavailable_dependency"}
                    ):
                        stats["unreadable_media_count"] += 1

                    local_media_payload = (
                        record["sha256"] is not None
                        or record["lfs_object_status"]
                        in {"present_size_matches", "present_and_hash_verified"}
                    )
                    for issue, condition, note in (
                        ("missing_source_attribution", record["source_status"] != "verified", "Source not verified."),
                        ("unresolved_license", record["license_decision"] != "approved", "License not approved."),
                        ("unverified_labels", record["label_status"] != "verified" or record["label"] is None, "Directory name remains a candidate label."),
                        ("annotations_not_verified", record["annotation_status"] != "verified", "Annotation level/status not verified."),
                        ("annotation_not_detected", record["annotation_availability"] == "not_detected" and record["annotation_status"] != "verified", "No same-stem annotation detected."),
                        ("unclear_split_assignment", record["split_status"] != "verified" or record["split"] is None, "Split not verified."),
                        ("unverified_source_video_identifier", record["source_video_id_status"] != "verified" or record["source_video_id"] is None, "Source-video identity not verified."),
                        ("missing_or_unavailable_lfs_payload", record["lfs_pointer_status"] == "valid" and record["lfs_object_status"] not in {"present_size_matches", "present_and_hash_verified"}, "LFS target not locally verified."),
                        ("malformed_lfs_pointer", record["lfs_pointer_status"] == "malformed", "Pointer header is malformed."),
                        ("unreadable_media", bool(record["error"]) or (local_media_payload and metadata_status != "ok"), record["error"] or record["metadata"].get("error") or "Media metadata unavailable."),
                    ):
                        if condition:
                            _add_stream_review(review, issue, record["path"], note)

                    content_digest = record["sha256"] or record["lfs_oid"]
                    if content_digest:
                        group = duplicate_index.setdefault(
                            content_digest,
                            {
                                "count": 0,
                                "splits": set(),
                                "classes": set(),
                                "file_types": set(),
                                "first_filename": path.name.casefold(),
                                "different_filenames": False,
                                "has_sha256": False,
                                "has_lfs_oid_only": False,
                                "sample_paths": [],
                            },
                        )
                        group["count"] += 1
                        if split_name:
                            group["splits"].add(split_name)
                        if class_name:
                            group["classes"].add(class_name)
                        group["file_types"].add(file_type)
                        group["different_filenames"] |= (
                            group["first_filename"] != path.name.casefold()
                        )
                        group["has_sha256"] |= record["sha256"] is not None
                        group["has_lfs_oid_only"] |= (
                            record["sha256"] is None and record["lfs_oid"] is not None
                        )
                        if len(group["sample_paths"]) < 10:
                            group["sample_paths"].append(record["path"])

                    source_candidate = (
                        record["source_video_id"] or record["source_video_id_candidate"]
                    )
                    if source_candidate:
                        source = source_index.setdefault(
                            source_candidate,
                            {"splits": {}, "verified": True},
                        )
                        source["verified"] &= (
                            record["source_video_id_status"] == "verified"
                            and record["source_video_id"] == source_candidate
                        )
                        split_key = split_name or "<unknown>"
                        source["splits"].setdefault(split_key, []).append(record["path"])

                    if (
                        record["label_status"] == "verified"
                        and record["split_status"] == "verified"
                        and record["source_video_id_status"] == "verified"
                        and record["label"]
                        and record["split"] in {"train", "validation", "test"}
                        and record["source_video_id"]
                    ):
                        verified_source_groups[(record["label"], record["split"])].add(
                            record["source_video_id"]
                        )
                elif file_type == "annotation":
                    stats["annotation_file_count"] += 1
                    if record["is_regular_file"]:
                        annotation_path = PurePosixPath(record["path"])
                        annotation_keys.add(
                            (str(annotation_path.parent), annotation_path.stem.casefold())
                        )
                elif file_type == "metadata":
                    stats["metadata_file_count"] += 1

                media = file_type in {"image", "video"}
                digest = record["sha256"] or record["lfs_oid"] if media else None
                metadata = record["metadata"]
                local_payload_available = (
                    record["content_state"] == "hydrated"
                    and record["sha256"] is not None
                ) or record["lfs_object_status"] in {
                    "present_size_matches",
                    "present_and_hash_verified",
                }
                evidence_notes = []
                if record["split_status"] != "verified":
                    evidence_notes.append("split is a path candidate")
                if record["label_status"] != "verified":
                    evidence_notes.append("directory label is unverified")
                if record["source_video_id_status"] != "verified":
                    evidence_notes.append("source-video ID is unverified")
                if record["lfs_pointer_status"] == "valid" and not local_payload_available:
                    evidence_notes.append("LFS payload not available locally")
                writer.writerow(
                    {
                        "relative_path": record["path"],
                        "file_type": file_type,
                        "dataset_source": record["dataset_source"] or "",
                        "source_url": record["source_url"] or "",
                        "source_status": record["source_status"],
                        "license_status": record["license_decision"],
                        "verification_status": record["verification_status"],
                        "split": record["split_candidate"] or "",
                        "split_status": record["split_status"],
                        "class": record["existing_directory_label"] or "",
                        "label_status": record["label_status"],
                        "file_size_bytes": record["size_bytes"],
                        "payload_size_bytes": record["payload_size_bytes"],
                        "is_symlink": record["is_symlink"],
                        "is_regular_file": record["is_regular_file"],
                        "lfs_pointer_status": record["lfs_pointer_status"],
                        "lfs_oid": record["lfs_oid"] or "",
                        "lfs_declared_size_bytes": (
                            record["payload_size_bytes"]
                            if record["lfs_pointer_status"] == "valid"
                            else ""
                        ),
                        "lfs_object_status": record["lfs_object_status"],
                        "local_payload_available": local_payload_available,
                        "sha256": record["sha256"] or "",
                        "sha256_basis": record["sha256_basis"] or "",
                        "duplicate_group_id": (
                            "sha256:" + digest if digest else ""
                        ),
                        "source_video_id": record["source_video_id"] or "",
                        "source_video_id_candidate": (
                            record["source_video_id_candidate"] or ""
                        ),
                        "source_video_id_status": record["source_video_id_status"],
                        "evidence_confidence_notes": "; ".join(evidence_notes),
                        "annotation_availability": (
                            "pending"
                            if media
                            else record["annotation_availability"]
                        ),
                        "annotation_status": record["annotation_status"],
                        "annotation_level": record["annotation_level"],
                        "metadata_status": metadata.get("status", ""),
                        "width": metadata.get("width", ""),
                        "height": metadata.get("height", ""),
                        "fps": metadata.get("fps", ""),
                        "frame_count": metadata.get("frame_count", ""),
                        "duration_seconds": metadata.get("duration_seconds", ""),
                        "error": record["error"] or metadata.get("error", ""),
                    }
                )

        annotation_fd, annotation_temp_name = tempfile.mkstemp(
            prefix="annotated_manifest.",
            suffix=".csv.tmp",
            dir=str(output_dir),
        )
        annotation_temp = Path(annotation_temp_name)
        temp_paths.append(annotation_temp)
        with temp_manifest.open("r", encoding="utf-8-sig", newline="") as source_file:
            with os.fdopen(
                annotation_fd,
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as output_file:
                reader = csv.DictReader(source_file)
                writer = csv.DictWriter(output_file, fieldnames=MANIFEST_CSV_FIELDS)
                writer.writeheader()
                for row in reader:
                    if row["file_type"] in {"image", "video"}:
                        relative = PurePosixPath(row["relative_path"])
                        annotation_key = (str(relative.parent), relative.stem.casefold())
                        row["annotation_availability"] = (
                            "matched_sibling_candidate"
                            if annotation_key in annotation_keys
                            else "not_detected"
                        )
                        if (
                            row["annotation_availability"] == "not_detected"
                            and row["annotation_status"] != "verified"
                        ):
                            _add_stream_review(
                                review,
                                "annotation_not_detected",
                                row["relative_path"],
                                "No same-stem annotation detected.",
                            )
                    writer.writerow(row)
        os.replace(str(annotation_temp), str(temp_manifest))
        temp_paths.remove(annotation_temp)

        scan_errors[:] = sorted(
            {
                (item["path"], item["error"])
                for item in scan_errors
            },
            key=lambda item: (item[0].casefold(), item[0], item[1]),
        )
        scan_errors[:] = [
            {"path": path, "error": error}
            for path, error in scan_errors
        ]
        duplicate_fd, duplicate_temp_name = tempfile.mkstemp(
            prefix="duplicate_report.",
            suffix=".csv.tmp",
            dir=str(output_dir),
        )
        temp_duplicates = Path(duplicate_temp_name)
        temp_paths.append(temp_duplicates)
        with os.fdopen(duplicate_fd, "w", encoding="utf-8-sig", newline="") as file_obj:
            writer = csv.DictWriter(file_obj, fieldnames=DUPLICATE_CSV_FIELDS)
            writer.writeheader()
            duplicate_group_count = sum(group["count"] > 1 for group in duplicate_index.values())
            cross_split_groups = sum(
                group["count"] > 1 and len(group["splits"]) > 1
                for group in duplicate_index.values()
            )
            cross_class_groups = sum(
                group["count"] > 1 and len(group["classes"]) > 1
                for group in duplicate_index.values()
            )
            with temp_manifest.open("r", encoding="utf-8-sig", newline="") as manifest_file:
                for row in csv.DictReader(manifest_file):
                    digest = row["sha256"] or row["lfs_oid"]
                    group = duplicate_index.get(digest)
                    if not group or group["count"] < 2:
                        continue
                    splits = sorted(group["splits"])
                    classes = sorted(group["classes"], key=lambda value: (value.casefold(), value))
                    evidence_type = (
                        "SHA-256 of accessible payload"
                        if group["has_sha256"]
                        else "LFS OID; payload unavailable for hash verification"
                    )
                    notes = []
                    if len(splits) > 1:
                        notes.append("exact content identifier spans split candidates")
                    if len(classes) > 1:
                        notes.append("exact content identifier spans class candidates")
                    if group["file_types"] == {"image"}:
                        notes.append("repeated extracted-frame payload")
                    if not group["has_sha256"]:
                        notes.append("expected payload identity only; media bytes not locally verified")
                    writer.writerow(
                        {
                            "finding_type": "exact_content_duplicate",
                            "duplicate_group_id": "sha256:" + digest,
                            "relative_path": row["relative_path"],
                            "split_candidate": row["split"],
                            "class_candidate": row["class"],
                            "file_type": row["file_type"],
                            "file_size_bytes": row["file_size_bytes"],
                            "sha256": row["sha256"],
                            "lfs_oid": row["lfs_oid"],
                            "duplicate_count": group["count"],
                            "group_split_candidates": ";".join(splits),
                            "group_class_candidates": ";".join(classes),
                            "evidence_type": evidence_type,
                            "confidence": "confirmed_identifier",
                                "notes": "; ".join(
                                    notes
                                    + (
                                        []
                                        if row["sha256"]
                                        else ["this member is represented by an LFS OID, not locally hashed bytes"]
                                    )
                                ),
                        }
                    )
                    if row["file_type"] == "video" and group["different_filenames"]:
                        writer.writerow(
                            {
                                "finding_type": "duplicate_video_different_filename",
                                "duplicate_group_id": "sha256:" + digest,
                                "relative_path": row["relative_path"],
                                "split_candidate": row["split"],
                                "class_candidate": row["class"],
                                "file_type": row["file_type"],
                                "file_size_bytes": row["file_size_bytes"],
                                "sha256": row["sha256"],
                                "lfs_oid": row["lfs_oid"],
                                "duplicate_count": group["count"],
                                "group_split_candidates": ";".join(splits),
                                "group_class_candidates": ";".join(classes),
                                "evidence_type": evidence_type,
                                "confidence": "confirmed_identifier",
                                "notes": "Exact content identifier repeats under a different filename.",
                            }
                        )

            source_overlaps = []
            for candidate, source in source_index.items():
                split_names = sorted(name for name in source["splits"] if name != "<unknown>")
                if len(split_names) > 1:
                    source_overlaps.append((candidate, source, split_names))
            source_overlaps.sort(key=lambda item: (item[0].casefold(), item[0]))
            for candidate, source, split_names in source_overlaps:
                verification = "verified_source_id" if source["verified"] else "filename_suspected"
                confidence = "high" if source["verified"] else "low_filename_only"
                for split_name in split_names:
                    for relative_path in source["splits"][split_name]:
                        writer.writerow(
                            {
                                "finding_type": "source_video_split_overlap",
                                "duplicate_group_id": "",
                                "relative_path": relative_path,
                                "split_candidate": split_name,
                                "class_candidate": "",
                                "file_type": "image_or_video",
                                "file_size_bytes": "",
                                "sha256": "",
                                "lfs_oid": "",
                                "duplicate_count": "",
                                "group_split_candidates": ";".join(split_names),
                                "group_class_candidates": "",
                                "evidence_type": verification,
                                "confidence": confidence,
                                "notes": (
                                    "source_video_id={}".format(candidate)
                                    if source["verified"]
                                    else "filename source candidate={}".format(candidate)
                                ),
                            }
                        )

        for issue, group in duplicate_index.items():
            if group["count"] > 1:
                if len(group["splits"]) > 1:
                    item = review.setdefault(
                        "cross_split_exact_duplicate",
                        {
                            "count": 0,
                            "examples": [],
                            "notes": "Content identifier spans split candidates.",
                        },
                    )
                    item["count"] += group["count"]
                    for path in group["sample_paths"]:
                        if len(item["examples"]) < 10 and path not in item["examples"]:
                            item["examples"].append(path)
                if len(group["classes"]) > 1:
                    item = review.setdefault(
                        "cross_class_exact_duplicate",
                        {
                            "count": 0,
                            "examples": [],
                            "notes": "Content identifier spans directory-label candidates.",
                        },
                    )
                    item["count"] += group["count"]
                    for path in group["sample_paths"]:
                        if len(item["examples"]) < 10 and path not in item["examples"]:
                            item["examples"].append(path)
        for candidate, source, split_names in source_overlaps:
            for split_name in split_names:
                for path in source["splits"][split_name]:
                    _add_stream_review(
                        review,
                        "possible_source_video_split_overlap",
                        path,
                        "source candidate={} ({})".format(
                            candidate,
                            "verified" if source["verified"] else "filename-derived suspicion",
                        ),
                    )

        duplicate_review_fd, review_temp_name = tempfile.mkstemp(
            prefix="review_list.",
            suffix=".csv.tmp",
            dir=str(output_dir),
        )
        temp_review = Path(review_temp_name)
        temp_paths.append(temp_review)
        with os.fdopen(duplicate_review_fd, "w", encoding="utf-8-sig", newline="") as file_obj:
            writer = csv.DictWriter(file_obj, fieldnames=REVIEW_CSV_FIELDS)
            writer.writeheader()
            for issue in sorted(review):
                item = review[issue]
                writer.writerow(
                    {
                        "issue": issue,
                        "count": item["count"],
                        "example_paths": ";".join(item["examples"]),
                        "notes": item["notes"],
                    }
                )

        groups_by_label_split = {
            label: {
                split: len(verified_source_groups.get((label, split), set()))
                for split in ("train", "validation", "test")
            }
            for label in sorted({label for label, _ in verified_source_groups})
        }
        insufficient_labels = [
            label
            for label, split_counts in groups_by_label_split.items()
            if any(split_counts[split] < 1 for split in ("train", "validation", "test"))
        ]
        license_blockers = [
            prefix
            for prefix, scope in review_scopes.items()
            if not (
                scope["license_decision"] == "approved"
                or (
                    scope["license_decision"] == "restricted"
                    and scope["license_purpose_authorized"]
                    and bool(scope["license_purpose"])
                )
            )
        ]
        labels_blocked = any(
            scope["labels_status"] != "verified"
            or scope["annotation_status"] != "verified"
            for scope in review_scopes.values()
        )
        labels_blocked = labels_blocked or stats["missing_verified_label"]
        cross_split_leakage = cross_split_groups > 0 or bool(source_overlaps)
        cross_class_conflicts = cross_class_groups > 0
        provenance_unverified = any(
            scope["source_status"] != "verified"
            for scope in review_scopes.values()
        )
        split_unverified = any(
            scope["split_status"] != "verified"
            or scope["source_video_id_status"] != "verified"
            for scope in review_scopes.values()
        )
        if stats["media_file_count"] == 0:
            status = "NOT_READY"
        elif license_blockers:
            status = "BLOCKED_BY_LICENSE"
        elif labels_blocked or cross_class_conflicts:
            status = "BLOCKED_BY_LABELS"
        elif cross_split_leakage:
            status = "BLOCKED_BY_SPLIT_LEAKAGE"
        elif (
            stats["missing_or_unavailable_lfs_payload_count"]
            or stats["unreadable_media_count"]
            or provenance_unverified
            or split_unverified
            or insufficient_labels
            or scan_errors
        ):
            status = "NOT_READY"
        else:
            status = "READY_FOR_REVIEW"
        blockers = []
        if not stats["media_file_count"]:
            blockers.append("No media files found.")
        if license_blockers:
            blockers.append("License is unverified or restricted use is not authorized.")
        if labels_blocked or cross_class_conflicts:
            blockers.append("Labels, annotations, or cross-class duplicates require review.")
        if cross_split_leakage:
            blockers.append("Exact duplicate payloads or source identifiers span split candidates.")
        if stats["missing_or_unavailable_lfs_payload_count"]:
            blockers.append("One or more LFS payloads are unavailable or invalid locally.")
        if stats["unreadable_media_count"]:
            blockers.append("One or more media payloads are unreadable or lack metadata.")
        if provenance_unverified:
            blockers.append("Dataset source provenance is not verified.")
        if split_unverified:
            blockers.append("Source-video IDs and split assignments are not verified.")
        if insufficient_labels:
            blockers.append("A verified source-group three-way split is not mechanically possible.")
        if scan_errors:
            blockers.append("One or more directories could not be completely inventoried.")

        summary = {
            "schema_version": 1,
            "tool_version": TOOL_VERSION,
            "root_name": root.name,
            "total_path_count": inventory["total_path_count"],
            "file_count": stats["file_count"],
            "regular_file_count": stats["regular_file_count"],
            "symlink_file_count": stats["symlink_file_count"],
            "special_file_count": stats["special_file_count"],
            "directory_count": inventory["directory_count"],
            "regular_directory_count": inventory["regular_directory_count"],
            "symlink_directory_count": inventory["symlink_directory_count"],
            "empty_directories": inventory["empty_directories"],
            "missing_expected_split_roots": sorted(
                {"train", "validation", "test"} - inventory["present_split_roots"]
            ),
            "media_file_count": stats["media_file_count"],
            "image_count": stats["image_count"],
            "video_count": stats["video_count"],
            "annotation_file_count": stats["annotation_file_count"],
            "metadata_file_count": stats["metadata_file_count"],
            "file_type_counts": dict(sorted(counters["file_types"].items())),
            "extension_counts": dict(sorted(counters["extensions"].items())),
            "class_folder_candidate_counts": dict(
                sorted(counters["class_candidates"].items())
            ),
            "split_candidate_counts": dict(
                sorted(counters["split_candidates"].items())
            ),
            "file_size_bytes": counters["sizes"],
            "lfs_pointer_status_counts": dict(
                sorted(counters["pointer_statuses"].items())
            ),
            "valid_lfs_pointer_count": stats["valid_lfs_pointer_count"],
            "malformed_lfs_pointer_count": stats["malformed_lfs_pointer_count"],
            "locally_available_lfs_payload_count": stats[
                "locally_available_lfs_payload_count"
            ],
            "missing_or_unavailable_lfs_payload_count": stats[
                "missing_or_unavailable_lfs_payload_count"
            ],
            "lfs_object_status_counts": dict(
                sorted(counters["lfs_object_statuses"].items())
            ),
            "accessible_media_payload_count": stats["accessible_media_payload_count"],
            "readable_media_metadata_count": stats["readable_media_metadata_count"],
            "unreadable_media_count": stats["unreadable_media_count"],
            "media_metadata_status_counts": dict(
                sorted(counters["metadata_statuses"].items())
            ),
            "exact_duplicate_group_count": duplicate_group_count,
            "cross_split_duplicate_group_count": cross_split_groups,
            "cross_class_duplicate_group_count": cross_class_groups,
            "source_video_split_overlap_count": len(source_overlaps),
            "review_issue_count": len(review),
            "source_video_overlap_evidence": (
                "none detected"
                if not source_overlaps
                else (
                    "verified ID"
                    if any(item[1]["verified"] for item in source_overlaps)
                    else "filename-derived candidates only"
                )
            ),
            "scan_error_count": len(scan_errors),
            "scan_errors": scan_errors[:20],
            "training_readiness": {
                "status": status,
                "automatic_training_started": False,
                "human_review_required": True,
                "verified_source_groups_by_label_and_split": groups_by_label_split,
                "statistical_sample_size_threshold": "not set; human review required",
                "blockers": blockers,
            },
        }
        readiness_fd, readiness_temp_name = tempfile.mkstemp(
            prefix="readiness_report.",
            suffix=".json.tmp",
            dir=str(output_dir),
        )
        temp_readiness = Path(readiness_temp_name)
        temp_paths.append(temp_readiness)
        with os.fdopen(readiness_fd, "w", encoding="utf-8") as file_obj:
            json.dump(summary, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
            file_obj.write("\n")

        for temporary, target in zip(
            temp_paths,
            (targets[0], targets[1], targets[2], targets[3]),
        ):
            os.replace(str(temporary), str(target))
        return summary, {
            "manifest": str(targets[0]),
            "duplicates": str(targets[1]),
            "review": str(targets[2]),
            "readiness": str(targets[3]),
        }
    except OSError:
        for temporary in temp_paths:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _add_stream_review(review, issue, path, notes):
    item = review.setdefault(issue, {"count": 0, "examples": [], "notes": notes})
    item["count"] += 1
    if path and len(item["examples"]) < 10 and path not in item["examples"]:
        item["examples"].append(path)


def _default_output_dir():
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Anomoly" / "dataset-audits"
    return Path.home() / ".cache" / "anomoly" / "dataset-audits"


def _load_review_config(path):
    if path is None:
        return validate_review_config(None)
    with Path(path).expanduser().open("r", encoding="utf-8") as file_obj:
        return validate_review_config(json.load(file_obj))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Inventory local dataset files and audit duplicates without downloading "
            "data or modifying source files."
        )
    )
    parser.add_argument(
        "--root",
        default=str(PROJECT_ROOT / "dataset"),
        help="Dataset directory to inspect (default: repository dataset directory).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(_default_output_dir()),
        help="New or empty output directory outside the repository.",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "json"),
        default="csv",
        help="Use streaming CSV output by default; JSON materializes the complete inventory.",
    )
    parser.add_argument(
        "--lfs-object-dir",
        help="Optional local Git LFS object directory; never fetched or modified.",
    )
    parser.add_argument(
        "--review-config",
        help="Optional human-reviewed JSON provenance/license/label evidence file.",
    )
    args = parser.parse_args(argv)
    try:
        config = _load_review_config(args.review_config)
        if args.format == "csv":
            summary, output_paths = audit_dataset_to_csv(
                args.root,
                args.output_dir,
                lfs_object_dir=args.lfs_object_dir,
                review_config=config,
            )
            result_summary = {
                "status": summary["training_readiness"]["status"],
                "file_count": summary["file_count"],
                "duplicate_group_count": summary["exact_duplicate_group_count"],
                "review_item_count": summary["review_issue_count"],
                "outputs": output_paths,
            }
        else:
            results = audit_dataset(
                args.root,
                lfs_object_dir=args.lfs_object_dir,
                review_config=config,
            )
            output_paths = write_audit_outputs(results, args.output_dir, args.root)
            result_summary = {
                "status": results["readiness"]["status"],
                "file_count": results["manifest"]["file_count"],
                "duplicate_group_count": len(results["duplicates"]["duplicate_groups"]),
                "review_item_count": len(results["review"]["items"]),
                "outputs": output_paths,
            }
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(2, "error: {}\n".format(error))
    print(
        json.dumps(
            result_summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()