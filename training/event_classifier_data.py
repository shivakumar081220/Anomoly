"""Adapters and reproducible group splitting for explicitly cached videos."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import random

from training.dataset_access import (
    ANNOTATION_EXTENSIONS,
    ARCHIVE_EXTENSIONS,
    DATASETS,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    get_cache_root,
    load_inventory,
)


ATM_LABELS = {
    "Exiting",
    "Looking_back_left",
    "Looking_back_right",
    "Normal",
    "Suspicious",
}


@dataclass(frozen=True)
class VideoRecord:
    path: str
    relative_path: str
    dataset_id: str
    dataset_version: int
    label: str
    source_group: str
    split_hint: str = None
    sha256: str = None


def _label_and_split(dataset_id, relative_path):
    parts = PurePosixPath(relative_path).parts
    if dataset_id == "atm_positions":
        if (
            len(parts) != 4
            or parts[0] != "Dataset_atm"
            or parts[2] != "vids"
            or parts[1] not in ATM_LABELS
        ):
            return None, None
        return parts[1], None

    if dataset_id == "anomalous_action":
        if "abnormal class" in parts:
            index = parts.index("abnormal class")
            if index + 2 != len(parts) - 1:
                return None, None
            return parts[index + 1], None
        normal_directory = "normal class - normal videos"
        if normal_directory in parts:
            index = parts.index(normal_directory)
            if index + 2 == len(parts) - 1 and parts[index + 1] == "Normal Videos":
                return "Normal", None
        return None, None

    if dataset_id == "xd_violence":
        if len(parts) != 3 or parts[0] not in {"train", "test"}:
            return None, None
        return parts[1], parts[0]

    raise ValueError("Unknown event-classifier dataset: {}".format(dataset_id))


def _source_group(dataset_id, relative_path, sha256):
    stem = PurePosixPath(relative_path).stem
    if dataset_id == "xd_violence":
        source = stem.split("___", 1)[0]
        match = re.search(r"(?:^|_)v=(.+)$", source)
        if match:
            return match.group(1)
        return source
    return sha256 or stem


def _interleave_splits(records):
    split_priority = {"train": 0, "test": 1, None: 2}
    buckets = defaultdict(list)
    for record in sorted(records, key=lambda item: item.relative_path):
        buckets[record.split_hint].append(record)
    split_hints = sorted(
        buckets,
        key=lambda hint: (split_priority.get(hint, 3), str(hint)),
    )
    interleaved = []
    while True:
        progressed = False
        for split_hint in split_hints:
            if buckets[split_hint]:
                interleaved.append(buckets[split_hint].pop(0))
                progressed = True
        if not progressed:
            return interleaved


def adapt_video_path(dataset_id, dataset_version, relative_path, local_path, sha256):
    if dataset_id not in DATASETS:
        raise ValueError("Unknown event-classifier dataset: {}".format(dataset_id))
    normalized_path = PurePosixPath(relative_path.replace("\\", "/")).as_posix()
    if PurePosixPath(normalized_path).suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    label_name, split_hint = _label_and_split(dataset_id, normalized_path)
    if label_name is None:
        return None
    return VideoRecord(
        path=str(local_path),
        relative_path=normalized_path,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        label="{}::{}".format(dataset_id, label_name),
        source_group=_source_group(dataset_id, normalized_path, sha256),
        split_hint=split_hint,
        sha256=sha256,
    )


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(root):
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"schema_version": 1, "selected_files": []}
    with manifest_path.open("r", encoding="utf-8") as file_obj:
        manifest = json.load(file_obj)
    if not isinstance(manifest, dict):
        raise ValueError("External dataset cache manifest is not a JSON object")
    schema_version = manifest.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError("Unsupported external dataset cache manifest version")
    if not isinstance(manifest.get("selected_files"), list):
        raise ValueError("External dataset cache manifest has no selected-file list")
    return manifest


def _safe_relative_path(relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Selected cache manifest has no relative dataset path")
    normalized = relative_path.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        path.is_absolute()
        or not path.parts
        or ":" in path.parts[0]
        or any(part in ("", ".", "..") for part in path.parts)
    ):
        raise ValueError("Selected cache manifest contains an unsafe dataset path")
    return path.as_posix()


def _record_from_manifest_item(dataset_id, item, root, inventory):
    relative_path = _safe_relative_path(item.get("dataset_path"))
    indexed_files = {
        entry["path"]: entry["size_bytes"]
        for entry in inventory.get("files", [])
        if isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
        and isinstance(entry.get("size_bytes"), int)
        and not isinstance(entry.get("size_bytes"), bool)
    }
    if relative_path not in indexed_files:
        raise ValueError("Selected cache manifest references an uninspected file")

    dataset_version = inventory["version"]
    selected_root = root / "selected" / dataset_id / "v{}".format(dataset_version)
    expected_path = selected_root.joinpath(*PurePosixPath(relative_path).parts)
    if expected_path.is_symlink() or not expected_path.is_file():
        raise FileNotFoundError("Selected video is missing or is not a regular file")
    try:
        expected_path.resolve().relative_to(selected_root.resolve())
    except ValueError as error:
        raise ValueError("Selected video resolves outside the external cache") from error
    if expected_path.stat().st_size != indexed_files[relative_path]:
        raise ValueError("Selected video size differs from the inspected inventory")

    manifest_path_value = item.get("cache_path")
    if not isinstance(manifest_path_value, str):
        raise ValueError("Selected video cache path is missing from the manifest")
    if Path(manifest_path_value).resolve() != expected_path.resolve():
        raise ValueError("Selected video cache path does not match its inventory path")

    sha256 = _file_sha256(expected_path)
    expected_sha256 = item.get("sha256")
    if (
        not isinstance(expected_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        or sha256 != expected_sha256
    ):
        raise ValueError("Selected video SHA-256 does not match its cache manifest")

    label_name, split_hint = _label_and_split(dataset_id, relative_path)
    if label_name is None:
        raise ValueError("Selected video has no recognized dataset label")
    return VideoRecord(
        path=str(expected_path),
        relative_path=relative_path,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        label="{}::{}".format(dataset_id, label_name),
        source_group=_source_group(dataset_id, relative_path, sha256),
        split_hint=split_hint,
        sha256=sha256,
    )


def _verified_manifest_videos(dataset_id, root, inventory):
    manifest = _read_manifest(root)
    dataset_version = inventory["version"]
    results = []
    for item in manifest["selected_files"]:
        if not isinstance(item, dict):
            raise ValueError("External cache manifest contains an invalid selected-file record")
        item_version = item.get("version")
        if (
            item.get("dataset_id") != dataset_id
            or isinstance(item_version, bool)
            or not isinstance(item_version, int)
            or item_version != dataset_version
        ):
            continue
        relative_path = _safe_relative_path(item.get("dataset_path"))
        if PurePosixPath(relative_path).suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        results.append(_record_from_manifest_item(dataset_id, item, root, inventory))
    return results


def _validate_video_file(video_path, clip_frames):
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not open the selected video")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count < 1 or width < 1 or height < 1:
            raise ValueError("Selected video has invalid dimensions or no frames")
        indices = np.linspace(0, frame_count - 1, clip_frames).round().astype(int)
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            has_frame, frame = capture.read()
            if not has_frame or frame is None or frame.size == 0:
                raise ValueError(
                    "Selected video cannot decode sampled frame {}".format(frame_index)
                )
        return {
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "fps": fps if fps > 0 else None,
        }
    except cv2.error as error:
        raise ValueError("OpenCV failed while decoding the selected video") from error
    finally:
        capture.release()


def _record_summary(record, video_info=None):
    summary = {
        "dataset_id": record.dataset_id,
        "dataset_version": record.dataset_version,
        "relative_path": record.relative_path,
        "label": record.label,
        "source_group": record.source_group,
        "sha256": record.sha256,
        "size_bytes": Path(record.path).stat().st_size,
    }
    if video_info is not None:
        summary["video"] = video_info
    return summary


def prepare_cached_videos(
    dataset_ids,
    cache_root=None,
    clip_frames=16,
    max_videos_per_dataset=0,
    max_videos_per_category=0,
    selected_paths=None,
    dataset_versions=None,
):
    if isinstance(clip_frames, bool) or not isinstance(clip_frames, int) or clip_frames < 1:
        raise ValueError("Clip frame count must be a positive integer")
    if not dataset_ids:
        raise ValueError("Select at least one dataset; no datasets are selected by default")
    if len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError("Dataset selections must be unique")
    for dataset_id in dataset_ids:
        if dataset_id not in DATASETS:
            raise ValueError("Unknown event-classifier dataset: {}".format(dataset_id))
    selected_paths = selected_paths or {}
    dataset_versions = dataset_versions or {}
    if not isinstance(selected_paths, dict) or not isinstance(dataset_versions, dict):
        raise ValueError("Selected paths and dataset versions must be mappings")
    if set(selected_paths) - set(dataset_ids) or set(dataset_versions) - set(dataset_ids):
        raise ValueError("Preparation filters reference an unselected dataset")
    requested_paths = {}
    for dataset_id, paths in selected_paths.items():
        if isinstance(paths, str) or not isinstance(paths, (list, tuple, set)):
            raise ValueError("Selected dataset paths must be a collection of file paths")
        requested_paths[dataset_id] = {_safe_relative_path(path) for path in paths}
    for version in dataset_versions.values():
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("Requested dataset versions must be positive integers")

    root = get_cache_root(cache_root)
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cache_root": str(root),
        "selected_datasets": sorted(dataset_ids),
        "clip_frames_checked": clip_frames,
        "datasets": {},
        "selected_non_video_files": [],
        "duplicate_files": [],
        "errors": [],
    }
    try:
        manifest = _read_manifest(root)
    except (OSError, ValueError) as error:
        report["errors"].append(
            {"type": "invalid_cache_manifest", "message": str(error)}
        )
        manifest = {"schema_version": 1, "selected_files": []}
    license_notes = {
        "atm_positions": (
            "Kaggle metadata reports MIT while the dataset description reports "
            "CC BY 4.0; confirm the applicable terms and attribution."
        ),
        "anomalous_action": (
            "CC BY-NC-SA 4.0; noncommercial use and share-alike obligations apply."
        ),
        "xd_violence": (
            "Kaggle lists the license as Unknown; do not assume training rights."
        ),
    }
    candidates = []
    items_by_dataset = defaultdict(list)
    for item in manifest["selected_files"]:
        if not isinstance(item, dict):
            report["errors"].append(
                {"type": "invalid_manifest_record", "message": "Selected-file entry is not an object"}
            )
            continue
        dataset_id = item.get("dataset_id")
        if dataset_id in dataset_ids:
            items_by_dataset[dataset_id].append(item)

    for dataset_id in sorted(dataset_ids):
        dataset_report = {
            "handle": DATASETS[dataset_id]["handle"],
            "version": None,
            "declared_license": "Unknown",
            "license_review_required": dataset_id
            in {"atm_positions", "anomalous_action", "xd_violence"},
            "license_notes": license_notes[dataset_id],
            "selected_file_count": 0,
            "selected_video_count": 0,
            "valid_video_count": 0,
            "class_counts": {},
            "source_group_method": (
                "source-video ID parsed from XD-Violence filename"
                if dataset_id == "xd_violence"
                else "exact-file SHA-256; source-scene IDs are not supplied"
            ),
        }
        try:
            inventory = load_inventory(
                dataset_id,
                root,
                version=dataset_versions.get(dataset_id),
            )
        except (OSError, ValueError) as error:
            report["errors"].append(
                {
                    "type": "inventory_error",
                    "dataset_id": dataset_id,
                    "message": str(error),
                }
            )
            report["datasets"][dataset_id] = dataset_report
            continue
        dataset_report["version"] = inventory["version"]
        dataset_report["declared_license"] = inventory.get("license") or "Unknown"
        indexed_files = {
            item["path"]: item["size_bytes"]
            for item in inventory.get("files", [])
            if isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and isinstance(item.get("size_bytes"), int)
            and not isinstance(item.get("size_bytes"), bool)
        }
        video_candidates = []
        seen_requested_paths = set()
        for item in items_by_dataset[dataset_id]:
            try:
                relative_path = _safe_relative_path(item.get("dataset_path"))
            except ValueError as error:
                report["errors"].append(
                    {
                        "type": "unsafe_dataset_path",
                        "dataset_id": dataset_id,
                        "message": str(error),
                    }
                )
                continue
            dataset_requested_paths = requested_paths.get(dataset_id)
            if (
                dataset_requested_paths is not None
                and relative_path not in dataset_requested_paths
            ):
                continue
            dataset_report["selected_file_count"] += 1
            seen_requested_paths.add(relative_path)
            item_version = item.get("version")
            if (
                isinstance(item_version, bool)
                or not isinstance(item_version, int)
                or item_version != inventory["version"]
            ):
                report["errors"].append(
                    {
                        "type": "stale_dataset_version",
                        "dataset_id": dataset_id,
                        "dataset_path": relative_path,
                    }
                )
                continue
            extension = PurePosixPath(relative_path).suffix.lower()
            if extension not in VIDEO_EXTENSIONS:
                if extension in ANNOTATION_EXTENSIONS or extension in IMAGE_EXTENSIONS or extension == ".py":
                    report["selected_non_video_files"].append(
                        {
                            "dataset_id": dataset_id,
                            "relative_path": relative_path,
                            "kind": (
                                "annotation"
                                if extension in ANNOTATION_EXTENSIONS
                                else "image"
                                if extension in IMAGE_EXTENSIONS
                                else "dataset_script"
                            ),
                            "status": "excluded_from_video_training",
                        }
                    )
                else:
                    report["errors"].append(
                        {
                            "type": (
                                "archive_selected"
                                if extension in ARCHIVE_EXTENSIONS
                                else "unsupported_format"
                            ),
                            "dataset_id": dataset_id,
                            "relative_path": relative_path,
                        }
                    )
                continue

            dataset_report["selected_video_count"] += 1
            try:
                if relative_path not in indexed_files:
                    raise ValueError("Selected video is absent from inspected metadata")
                record = _record_from_manifest_item(dataset_id, item, root, inventory)
                video_candidates.append(record)
            except (FileNotFoundError, OSError, ValueError) as error:
                report["errors"].append(
                    {
                        "type": "invalid_video_file",
                        "dataset_id": dataset_id,
                        "relative_path": relative_path,
                        "message": str(error),
                    }
                )
        if dataset_id in requested_paths:
            missing_paths = sorted(requested_paths[dataset_id] - seen_requested_paths)
            for relative_path in missing_paths:
                report["errors"].append(
                    {
                        "type": "missing_saved_selection",
                        "dataset_id": dataset_id,
                        "relative_path": relative_path,
                    }
                )
        dataset_report["valid_video_count"] = len(video_candidates)
        candidates.extend(video_candidates)
        report["datasets"][dataset_id] = dataset_report

    by_hash = defaultdict(list)
    for record in candidates:
        by_hash[record.sha256].append(record)
    unique_records = []
    for sha256 in sorted(by_hash):
        duplicates = sorted(
            by_hash[sha256],
            key=lambda record: (record.dataset_id, record.relative_path),
        )
        labels = {record.label for record in duplicates}
        if len(labels) > 1:
            report["errors"].append(
                {
                    "type": "duplicate_hash_conflicting_labels",
                    "sha256": sha256,
                    "records": [_record_summary(record) for record in duplicates],
                }
            )
            continue
        unique_records.append(duplicates[0])
        if len(duplicates) > 1:
            report["duplicate_files"].append(
                {
                    "sha256": sha256,
                    "canonical": _record_summary(duplicates[0]),
                    "excluded_duplicates": [
                        _record_summary(record) for record in duplicates[1:]
                    ],
                    "reason": "Identical video bytes are retained only once.",
                }
            )

    validated_records = []
    for record in unique_records:
        try:
            video_info = _validate_video_file(record.path, clip_frames)
            validated_records.append(record)
            report.setdefault("validated_videos", []).append(
                _record_summary(record, video_info)
            )
        except (OSError, ValueError, RuntimeError) as error:
            report["errors"].append(
                {
                    "type": "unreadable_video",
                    "dataset_id": record.dataset_id,
                    "relative_path": record.relative_path,
                    "message": str(error),
                }
            )

    for dataset_id, dataset_report in report["datasets"].items():
        dataset_records = [
            record for record in validated_records if record.dataset_id == dataset_id
        ]
        dataset_report["validated_video_count"] = len(dataset_records)
        dataset_report["class_counts"] = dict(
            sorted(
                Counter(record.label for record in dataset_records).items()
            )
        )
        if dataset_report["selected_video_count"] == 0:
            report["errors"].append(
                {
                    "type": "no_selected_videos",
                    "dataset_id": dataset_id,
                    "message": "No selected video files were found for this dataset.",
                }
            )

    if not validated_records:
        report["errors"].append(
            {
                "type": "no_valid_videos",
                "message": "No selected videos passed cache, label, and decode validation.",
            }
        )

    limited_records = _apply_limits(
        sorted(
            validated_records,
            key=lambda record: (record.dataset_id, record.label, record.relative_path),
        ),
        max_videos_per_dataset=max_videos_per_dataset,
        max_videos_per_category=max_videos_per_category,
    )
    report["training_selection"] = {
        "valid_video_count": len(limited_records),
        "class_counts": dict(sorted(Counter(record.label for record in limited_records).items())),
        "max_videos_per_dataset": max_videos_per_dataset,
        "max_videos_per_category": max_videos_per_category,
    }
    report["is_valid"] = not report["errors"] and bool(limited_records)
    return limited_records, report

    indexed_files = {
        item["path"]: item["size_bytes"]
        for item in inventory.get("files", [])
        if isinstance(item, dict) and "path" in item and "size_bytes" in item
    }
    dataset_version = inventory["version"]
    selected_root = root / "selected" / dataset_id / "v{}".format(dataset_version)
    results = []
    for item in manifest.get("selected_files", []):
        if item.get("dataset_id") != dataset_id or item.get("version") != dataset_version:
            continue
        relative_path = item.get("dataset_path")
        if not isinstance(relative_path, str) or relative_path not in indexed_files:
            raise ValueError("Selected cache manifest references an uninspected file")
        if PurePosixPath(relative_path).suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        expected_path = selected_root.joinpath(*PurePosixPath(relative_path).parts)
        if expected_path.is_symlink() or not expected_path.is_file():
            raise FileNotFoundError("Selected video is missing or is not a regular file")
        try:
            expected_path.resolve().relative_to(selected_root.resolve())
        except ValueError as error:
            raise ValueError("Selected video resolves outside the external cache") from error
        if expected_path.stat().st_size != indexed_files[relative_path]:
            raise ValueError("Selected video size differs from the inspected inventory")
        manifest_path_value = item.get("cache_path")
        if not isinstance(manifest_path_value, str):
            raise ValueError("Selected video cache path is missing from the manifest")
        if Path(manifest_path_value).resolve() != expected_path.resolve():
            raise ValueError("Selected video cache path does not match its inventory path")
        record = adapt_video_path(
            dataset_id,
            dataset_version,
            relative_path,
            expected_path,
            item.get("sha256"),
        )
        if record is not None:
            results.append(record)
    return results


def _apply_limits(records, max_videos_per_dataset=0, max_videos_per_category=0):
    for name, value in (
        ("max_videos_per_dataset", max_videos_per_dataset),
        ("max_videos_per_category", max_videos_per_category),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("{} must be a non-negative integer".format(name))

    grouped = defaultdict(list)
    for record in records:
        grouped[(record.dataset_id, record.label)].append(record)

    limited = []
    for key in sorted(grouped):
        category_records = _interleave_splits(grouped[key])
        if max_videos_per_category:
            category_records = category_records[:max_videos_per_category]
        limited.extend(category_records)

    if not max_videos_per_dataset:
        return limited

    by_dataset = defaultdict(lambda: defaultdict(list))
    for record in limited:
        by_dataset[record.dataset_id][record.label].append(record)
    capped = []
    for dataset_id in sorted(by_dataset):
        label_buckets = by_dataset[dataset_id]
        label_buckets = {
            label: _interleave_splits(label_records)
            for label, label_records in label_buckets.items()
        }
        positions = {label: 0 for label in label_buckets}
        dataset_records = []
        while len(dataset_records) < max_videos_per_dataset:
            progressed = False
            for label in sorted(label_buckets):
                position = positions[label]
                if position < len(label_buckets[label]):
                    dataset_records.append(label_buckets[label][position])
                    positions[label] += 1
                    progressed = True
                    if len(dataset_records) >= max_videos_per_dataset:
                        break
            if not progressed or len(dataset_records) >= max_videos_per_dataset:
                break
        capped.extend(dataset_records)
    return capped


def collect_cached_videos(
    dataset_ids,
    cache_root=None,
    max_videos_per_dataset=0,
    max_videos_per_category=0,
):
    if not dataset_ids:
        raise ValueError("Select at least one dataset; no datasets are selected by default")
    if len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError("Dataset selections must be unique")
    for dataset_id in dataset_ids:
        if dataset_id not in DATASETS:
            raise ValueError("Unknown event-classifier dataset: {}".format(dataset_id))

    root = get_cache_root(cache_root)
    records = []
    for dataset_id in dataset_ids:
        inventory = load_inventory(dataset_id, root)
        records.extend(_verified_manifest_videos(dataset_id, root, inventory))
    records.sort(key=lambda item: (item.dataset_id, item.label, item.relative_path))
    return _apply_limits(
        records,
        max_videos_per_dataset=max_videos_per_dataset,
        max_videos_per_category=max_videos_per_category,
    )


def split_video_records(
    records,
    seed=42,
    validation_fraction=0.15,
    test_fraction=0.15,
):
    if not records:
        raise ValueError("No explicitly selected cached videos are available for training")
    if (
        validation_fraction <= 0
        or test_fraction <= 0
        or validation_fraction + test_fraction >= 1
    ):
        raise ValueError("Validation and test fractions must be positive and sum to less than one")

    groups = defaultdict(list)
    for record in records:
        groups[(record.dataset_id, record.source_group)].append(record)

    group_by_label = defaultdict(list)
    for group_key, group_records in groups.items():
        labels = {record.label for record in group_records}
        if len(labels) != 1:
            raise ValueError("A source group has incompatible event labels: {}".format(group_key))
        split_hints = {record.split_hint for record in group_records}
        if len(split_hints) != 1:
            raise ValueError("A source group crosses the published train/test split")
        group_by_label[next(iter(labels))].append(
            (group_key, next(iter(split_hints)), group_records)
        )

    assignments = {}
    rng = random.Random(seed)
    for label in sorted(group_by_label):
        label_groups = sorted(group_by_label[label], key=lambda group: group[0])
        official_test = [group for group in label_groups if group[1] == "test"]
        official_train = [group for group in label_groups if group[1] == "train"]
        has_official_split = bool(official_test or official_train)

        if has_official_split:
            unassigned = [group for group in label_groups if group[1] is None]
            if unassigned:
                raise ValueError("Dataset mixes official and unassigned splits for {}".format(label))
            if not official_test or len(official_train) < 2:
                raise ValueError(
                    "{} needs an official test source and at least two train sources; found "
                    "{} train and {} test source groups".format(
                        label,
                        len(official_train),
                        len(official_test),
                    )
                )
            rng.shuffle(official_train)
            validation_count = max(
                1,
                round(
                    len(official_train)
                    * validation_fraction
                    / (1 - test_fraction)
                ),
            )
            validation_count = min(validation_count, len(official_train) - 1)
            for group in official_test:
                assignments[group[0]] = "test"
            for group in official_train[:validation_count]:
                assignments[group[0]] = "validation"
            for group in official_train[validation_count:]:
                assignments[group[0]] = "train"
        else:
            if len(label_groups) < 3:
                raise ValueError(
                    "{} needs at least three independent source groups for train/validation/"
                    "test; found {}".format(label, len(label_groups))
                )
            rng.shuffle(label_groups)
            test_count = max(1, round(len(label_groups) * test_fraction))
            validation_count = max(1, round(len(label_groups) * validation_fraction))
            while test_count + validation_count >= len(label_groups):
                if validation_count > 1:
                    validation_count -= 1
                elif test_count > 1:
                    test_count -= 1
                else:
                    raise ValueError("Not enough independent source groups for {}".format(label))
            for group in label_groups[:test_count]:
                assignments[group[0]] = "test"
            for group in label_groups[test_count:test_count + validation_count]:
                assignments[group[0]] = "validation"
            for group in label_groups[test_count + validation_count:]:
                assignments[group[0]] = "train"

    splits = {"train": [], "validation": [], "test": []}
    for group_key, group_records in groups.items():
        split = assignments[group_key]
        splits[split].extend(group_records)
    for split_records in splits.values():
        split_records.sort(key=lambda item: (item.label, item.relative_path))
    return splits
