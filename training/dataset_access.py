"""Metadata-first Kaggle access with explicit, per-file external caching."""

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "anomoly" / "datasets"
MANIFEST_FILENAME = "manifest.json"
PAGE_SIZE = 200
MAX_METADATA_PAGES = 1000

DATASETS = {
    "atm_positions": {
        "handle": "ashlinfurtado/atm-positions",
        "metadata_url": "https://www.kaggle.com/api/v1/datasets/view/",
        "files_url": "https://www.kaggle.com/api/v1/datasets/list/",
    },
    "anomalous_action": {
        "handle": "sayantanroy10121999/anomalous-action-detection-dataset",
        "metadata_url": "https://www.kaggle.com/api/v1/datasets/view/",
        "files_url": "https://www.kaggle.com/api/v1/datasets/list/",
    },
    "xd_violence": {
        "handle": "bypktt/xd-violence",
        "metadata_url": "https://www.kaggle.com/api/v1/datasets/view/",
        "files_url": "https://www.kaggle.com/api/v1/datasets/list/",
    },
}

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
ANNOTATION_EXTENSIONS = {
    ".csv",
    ".json",
    ".jsonl",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
ARCHIVE_EXTENSIONS = {
    ".7z",
    ".bz2",
    ".gz",
    ".lz4",
    ".rar",
    ".tar",
    ".tgz",
    ".xz",
    ".zip",
    ".zst",
}


def get_cache_root(cache_root=None):
    configured_root = cache_root or os.environ.get("ANOMOLOY_DATA_CACHE")
    root = Path(configured_root).expanduser() if configured_root else DEFAULT_CACHE_ROOT
    root = root.resolve()
    try:
        root.relative_to(PROJECT_ROOT)
    except ValueError:
        return root
    raise ValueError("Dataset cache must be outside the project directory")


def _dataset(dataset_id):
    try:
        return DATASETS[dataset_id]
    except KeyError as error:
        raise ValueError("Unknown Kaggle dataset identifier: {}".format(dataset_id)) from error


def _request_json(url, timeout=30):
    request = Request(
        url,
        headers={"User-Agent": "Anomoly-dataset-metadata-audit/1.0"},
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("Kaggle returned an invalid JSON object")
    return payload


def _metadata_value(metadata, field):
    value = metadata.get(field)
    if value is None:
        value = metadata.get(field + "Nullable")
    return value


def _fetch_dataset_metadata(dataset_id):
    spec = _dataset(dataset_id)
    return _request_json(spec["metadata_url"] + spec["handle"])


def _fetch_dataset_files(dataset_id, page_size=PAGE_SIZE):
    if not 1 <= page_size <= PAGE_SIZE:
        raise ValueError("Kaggle page size must be between 1 and {}".format(PAGE_SIZE))
    spec = _dataset(dataset_id)
    files = []
    seen_paths = set()
    seen_tokens = set()
    page_token = None

    for _ in range(MAX_METADATA_PAGES):
        query = {"pageSize": page_size}
        if page_token:
            query["pageToken"] = page_token
        url = "{}{}?{}".format(
            spec["files_url"],
            spec["handle"],
            urlencode(query),
        )
        response = _request_json(url)
        page_files = response.get("datasetFiles")
        if not isinstance(page_files, list):
            raise ValueError("Kaggle file-list response is missing datasetFiles")
        for item in page_files:
            if not isinstance(item, dict):
                raise ValueError("Kaggle returned an invalid dataset file record")
            file_path = item.get("name") or item.get("nameNullable")
            size = item.get("totalBytes")
            if not isinstance(file_path, str) or not file_path:
                raise ValueError("Kaggle returned a file record without a path")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError("Kaggle returned an invalid size for {}".format(file_path))
            normalized_path = _validate_relative_file_path(file_path)
            if normalized_path in seen_paths:
                raise ValueError("Kaggle returned a duplicate path: {}".format(normalized_path))
            seen_paths.add(normalized_path)
            files.append({"path": normalized_path, "size_bytes": size})

        page_token = response.get("nextPageToken")
        if not page_token:
            return sorted(files, key=lambda item: item["path"].casefold())
        if page_token in seen_tokens:
            raise ValueError("Kaggle repeated a file-list pagination token")
        seen_tokens.add(page_token)

    raise RuntimeError("Kaggle file listing exceeded the pagination safety limit")


def _validate_relative_file_path(file_path):
    normalized = file_path.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or any(part in ("", ".", "..") for part in path.parts)
        or ":" in path.parts[0]
    ):
        raise ValueError("Dataset file path must be a safe relative path")
    return path.as_posix()


def _parent_label_candidate(file_path):
    path = PurePosixPath(file_path)
    parents = list(path.parts[:-1])
    structural_directories = {"frames", "images", "test", "train", "videos", "vids"}
    while len(parents) > 1 and parents[-1].casefold() in structural_directories:
        parents.pop()
    if len(parents) < 2:
        return None
    return parents[-1]


def _build_summary(dataset_id, metadata, files):
    extensions = Counter()
    extension_bytes = Counter()
    video_label_candidates = Counter()
    image_label_candidates = Counter()
    top_level_directories = Counter()
    annotation_files = []
    video_files = []
    image_files = []
    for item in files:
        file_path = item["path"]
        size = item["size_bytes"]
        extension = PurePosixPath(file_path).suffix.lower() or "<no extension>"
        extensions[extension] += 1
        extension_bytes[extension] += size
        path_parts = PurePosixPath(file_path).parts
        if len(path_parts) > 1:
            top_level_directories[path_parts[0]] += 1
        if extension in VIDEO_EXTENSIONS:
            video_files.append(item)
            label_candidate = _parent_label_candidate(file_path)
            if label_candidate:
                video_label_candidates[label_candidate] += 1
        elif extension in IMAGE_EXTENSIONS:
            image_files.append(item)
            label_candidate = _parent_label_candidate(file_path)
            if label_candidate:
                image_label_candidates[label_candidate] += 1
        elif extension in ANNOTATION_EXTENSIONS:
            annotation_files.append(item)

    video_sizes = [item["size_bytes"] for item in video_files]
    return {
        "dataset_id": dataset_id,
        "handle": DATASETS[dataset_id]["handle"],
        "title": _metadata_value(metadata, "title"),
        "version": _metadata_value(metadata, "currentVersionNumber"),
        "license": _metadata_value(metadata, "licenseName") or "Unknown",
        "reported_total_bytes": _metadata_value(metadata, "totalBytes"),
        "listed_total_bytes": sum(item["size_bytes"] for item in files),
        "file_count": len(files),
        "file_formats": dict(sorted(extensions.items())),
        "file_bytes_by_format": dict(sorted(extension_bytes.items())),
        "video_count": len(video_files),
        "image_count": len(image_files),
        "video_bytes": sum(video_sizes),
        "video_size_bytes": {
            "minimum": min(video_sizes) if video_sizes else None,
            "maximum": max(video_sizes) if video_sizes else None,
        },
        "annotation_file_count": len(annotation_files),
        "annotation_candidates": annotation_files,
        "video_directory_label_candidates": dict(sorted(video_label_candidates.items())),
        "image_directory_label_candidates": dict(sorted(image_label_candidates.items())),
        "top_level_directory_counts": dict(sorted(top_level_directories.items())),
        "sample_files": files[:10],
        "files": files,
        "annotation_semantics": (
            "File extensions and directory names are candidates only; "
            "annotation meaning requires inspecting the actual annotation content."
        ),
    }


def inspect_dataset(dataset_id, page_size=PAGE_SIZE):
    metadata = _fetch_dataset_metadata(dataset_id)
    version = _metadata_value(metadata, "currentVersionNumber")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("Kaggle metadata did not provide a valid current dataset version")
    files = _fetch_dataset_files(dataset_id, page_size=page_size)
    summary = _build_summary(dataset_id, metadata, files)
    summary["version"] = version
    return summary


def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
            file_obj.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def save_inventory(inventory, cache_root=None):
    root = get_cache_root(cache_root)
    dataset_id = inventory.get("dataset_id")
    _dataset(dataset_id)
    version = inventory.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("Inventory must contain a valid dataset version")
    path = root / "metadata" / "{}-v{}.json".format(dataset_id, version)
    _atomic_write_json(path, inventory)
    return path


def load_inventory(dataset_id, cache_root=None, version=None):
    _dataset(dataset_id)
    root = get_cache_root(cache_root)
    matching = sorted((root / "metadata").glob("{}-v*.json".format(dataset_id)))
    if not matching:
        raise FileNotFoundError(
            "No inventory found for {}. Run training.dataset_inspector first.".format(dataset_id)
        )
    if version is not None:
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("Requested inventory version must be a positive integer")
        path = root / "metadata" / "{}-v{}.json".format(dataset_id, version)
        if not path.is_file():
            raise FileNotFoundError(
                "No cached inventory found for {} version {}".format(dataset_id, version)
            )
    else:
        versioned_paths = []
        for candidate in matching:
            match = re.fullmatch(r"{}-v(\d+)\.json".format(re.escape(dataset_id)), candidate.name)
            if match:
                versioned_paths.append((int(match.group(1)), candidate))
        if not versioned_paths:
            raise ValueError("No versioned metadata inventory exists for {}".format(dataset_id))
        path = max(versioned_paths, key=lambda item: item[0])[1]
    with path.open("r", encoding="utf-8") as file_obj:
        inventory = json.load(file_obj)
    if not isinstance(inventory, dict):
        raise ValueError("Cached Kaggle inventory is not a JSON object")
    if inventory.get("dataset_id") != dataset_id:
        raise ValueError("Cached inventory does not match the requested dataset")
    version = inventory.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("Cached Kaggle inventory has an invalid dataset version")
    if not isinstance(inventory.get("files"), list):
        raise ValueError("Cached Kaggle inventory has no file list")
    return inventory


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_cached_file(cache_root, dataset_id, version, file_path, local_path, size, sha256):
    manifest_path = cache_root / MANIFEST_FILENAME
    manifest = {"schema_version": 1, "selected_files": []}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as file_obj:
            manifest = json.load(file_obj)
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported external dataset cache manifest version")
    records = manifest.setdefault("selected_files", [])
    records = [
        item
        for item in records
        if not (
            item.get("dataset_id") == dataset_id
            and item.get("version") == version
            and item.get("dataset_path") == file_path
        )
    ]
    records.append(
        {
            "dataset_id": dataset_id,
            "handle": DATASETS[dataset_id]["handle"],
            "version": version,
            "dataset_path": file_path,
            "cache_path": str(local_path),
            "size_bytes": size,
            "sha256": sha256,
            "cached_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    manifest["selected_files"] = sorted(
        records,
        key=lambda item: (
            item["dataset_id"],
            item["version"],
            item["dataset_path"],
        ),
    )
    _atomic_write_json(manifest_path, manifest)


def _completion_marker_path(cache_root, dataset_id, version, file_path):
    owner, dataset = DATASETS[dataset_id]["handle"].split("/", 1)
    selected_root = cache_root / "selected" / dataset_id / "v{}".format(version)
    return (
        selected_root
        / ".complete"
        / "datasets"
        / owner
        / dataset
        / str(version)
        / (Path(*PurePosixPath(file_path).parts).as_posix() + ".complete")
    )


def download_selected_file(dataset_id, file_path, inventory=None, cache_root=None):
    spec = _dataset(dataset_id)
    inventory = inventory or load_inventory(dataset_id, cache_root)
    if inventory.get("dataset_id") != dataset_id:
        raise ValueError("Inventory does not match the requested dataset")
    relative_path = _validate_relative_file_path(file_path)
    if PurePosixPath(relative_path).suffix.lower() in ARCHIVE_EXTENSIONS:
        raise ValueError("Archive downloads are disabled; select an individual dataset file")
    indexed = {
        item["path"]: item["size_bytes"]
        for item in inventory.get("files", [])
        if isinstance(item, dict) and "path" in item and "size_bytes" in item
    }
    if relative_path not in indexed:
        raise ValueError("Requested file is absent from the inspected inventory")

    version = inventory.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("Inventory must contain a valid dataset version")
    root = get_cache_root(cache_root)
    selected_root = root / "selected" / dataset_id / "v{}".format(version)
    local_path = selected_root.joinpath(*PurePosixPath(relative_path).parts)
    try:
        local_path.resolve().relative_to(selected_root.resolve())
    except ValueError as error:
        raise ValueError("Selected file resolves outside the external cache") from error

    expected_size = indexed[relative_path]
    if local_path.is_file() and local_path.stat().st_size == expected_size:
        sha256 = _file_sha256(local_path)
        _record_cached_file(root, dataset_id, version, relative_path, local_path, expected_size, sha256)
        return {"path": str(local_path), "size_bytes": expected_size, "sha256": sha256, "cached": True}

    if local_path.exists():
        if not local_path.is_file() or local_path.is_symlink():
            raise ValueError("Selected cache path is not a regular file")
        local_path.unlink()
    local_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub
    except ImportError as error:
        raise ImportError(
            "Selective dataset retrieval requires kagglehub. Install requirements-datasets.txt."
        ) from error

    versioned_handle = "{}/versions/{}".format(spec["handle"], version)
    downloaded_path = kagglehub.dataset_download(
        versioned_handle,
        path=relative_path,
        output_dir=str(selected_root),
    )
    resolved_download = Path(downloaded_path).resolve()
    try:
        resolved_download.relative_to(selected_root.resolve())
    except ValueError as error:
        raise RuntimeError("KaggleHub returned a path outside the configured cache") from error
    if not resolved_download.is_file():
        raise RuntimeError("KaggleHub did not return the requested individual file")
    actual_size = resolved_download.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            "Downloaded file size {} did not match inspected metadata {}".format(
                actual_size,
                expected_size,
            )
        )
    sha256 = _file_sha256(resolved_download)
    _record_cached_file(
        root,
        dataset_id,
        version,
        relative_path,
        resolved_download,
        actual_size,
        sha256,
    )
    return {
        "path": str(resolved_download),
        "size_bytes": actual_size,
        "sha256": sha256,
        "cached": False,
    }


def cleanup_selected_files(cache_root=None, dataset_id=None):
    root = get_cache_root(cache_root)
    if dataset_id is not None:
        _dataset(dataset_id)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return []
    with manifest_path.open("r", encoding="utf-8") as file_obj:
        manifest = json.load(file_obj)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported external dataset cache manifest version")

    removed = []
    retained = []
    for item in manifest.get("selected_files", []):
        if dataset_id is not None and item.get("dataset_id") != dataset_id:
            retained.append(item)
            continue
        candidate = Path(item.get("cache_path", ""))
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            retained.append(item)
            continue
        if candidate.is_symlink():
            retained.append(item)
            continue
        if candidate.is_file():
            candidate.unlink()
            removed.append(str(candidate))
            dataset_id_for_marker = item.get("dataset_id")
            version = item.get("version")
            file_path = item.get("dataset_path")
            if (
                dataset_id_for_marker in DATASETS
                and isinstance(version, int)
                and not isinstance(version, bool)
                and version > 0
                and isinstance(file_path, str)
            ):
                relative_file_path = _validate_relative_file_path(file_path)
                marker = _completion_marker_path(
                    root,
                    dataset_id_for_marker,
                    version,
                    relative_file_path,
                )
                try:
                    marker.resolve().relative_to(
                        (root / "selected" / dataset_id_for_marker / "v{}".format(version)).resolve()
                    )
                except ValueError as error:
                    raise ValueError("KaggleHub marker resolves outside the external cache") from error
                if marker.is_file() and not marker.is_symlink():
                    marker.unlink()
        else:
            retained.append(item)
    manifest["selected_files"] = retained
    _atomic_write_json(manifest_path, manifest)
    return removed


def format_inventory_summary(inventory):
    return {
        "dataset_id": inventory["dataset_id"],
        "handle": inventory["handle"],
        "version": inventory["version"],
        "title": inventory.get("title"),
        "license": inventory.get("license"),
        "file_count": inventory["file_count"],
        "listed_total_bytes": inventory["listed_total_bytes"],
        "video_count": inventory["video_count"],
        "image_count": inventory["image_count"],
        "video_bytes": inventory["video_bytes"],
        "video_size_bytes": inventory["video_size_bytes"],
        "annotation_file_count": inventory["annotation_file_count"],
        "annotation_candidates": inventory["annotation_candidates"],
        "file_formats": inventory["file_formats"],
        "video_directory_label_candidates": inventory[
            "video_directory_label_candidates"
        ],
        "image_directory_label_candidates": inventory[
            "image_directory_label_candidates"
        ],
        "top_level_directory_counts": inventory["top_level_directory_counts"],
        "sample_files": inventory["sample_files"],
    }
