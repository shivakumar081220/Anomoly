import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training import dataset_access


def _file(path, size=1):
    return {"name": path, "totalBytes": size}


def test_file_listing_follows_pagination_and_rejects_repeated_tokens(monkeypatch):
    responses = iter(
        [
            {"datasetFiles": [_file("train/Arrest/01.mp4", 10)], "nextPageToken": "next"},
            {"datasetFiles": [_file("train/Normal/02.mp4", 20)]},
        ]
    )
    requested = []

    def fake_request(url):
        requested.append(url)
        return next(responses)

    monkeypatch.setattr(dataset_access, "_request_json", fake_request)
    files = dataset_access._fetch_dataset_files("anomalous_action")

    assert files == [
        {"path": "train/Arrest/01.mp4", "size_bytes": 10},
        {"path": "train/Normal/02.mp4", "size_bytes": 20},
    ]
    assert len(requested) == 2
    assert "pageToken=next" in requested[1]

    monkeypatch.setattr(
        dataset_access,
        "_request_json",
        lambda _url: {"datasetFiles": [], "nextPageToken": "repeat"},
    )
    with pytest.raises(ValueError, match="repeated"):
        dataset_access._fetch_dataset_files("atm_positions")


def test_inspection_reports_extensions_and_directory_candidates(monkeypatch):
    metadata = {
        "title": "Sample",
        "currentVersionNumber": 3,
        "licenseName": "Unknown",
        "totalBytes": 31,
    }
    files = [
        {"path": "train/Arrest/01.mp4", "size_bytes": 10},
        {"path": "train/Arrest/notes.txt", "size_bytes": 1},
        {"path": "Dataset_atm/Exiting/1.jpg", "size_bytes": 20},
    ]
    monkeypatch.setattr(dataset_access, "_fetch_dataset_metadata", lambda _id: metadata)
    monkeypatch.setattr(dataset_access, "_fetch_dataset_files", lambda *_args, **_kwargs: files)

    report = dataset_access.inspect_dataset("anomalous_action")

    assert report["version"] == 3
    assert report["file_formats"] == {".jpg": 1, ".mp4": 1, ".txt": 1}
    assert report["video_count"] == 1
    assert report["image_count"] == 1
    assert report["annotation_file_count"] == 1
    assert report["video_directory_label_candidates"] == {"Arrest": 1}
    assert report["image_directory_label_candidates"] == {"Exiting": 1}
    assert "candidates only" in report["annotation_semantics"]


def test_cache_must_be_outside_project(tmp_path):
    with pytest.raises(ValueError, match="outside the project"):
        dataset_access.get_cache_root(dataset_access.PROJECT_ROOT / "training" / "cache")
    assert dataset_access.get_cache_root(tmp_path) == tmp_path.resolve()


def test_selective_download_uses_one_path_and_reuses_cached_file(
    monkeypatch,
    tmp_path,
):
    cache_root = tmp_path / "external-cache"
    contents = b"sample video"
    inventory = {
        "dataset_id": "anomalous_action",
        "handle": dataset_access.DATASETS["anomalous_action"]["handle"],
        "version": 1,
        "files": [{"path": "train/Arrest/01.mp4", "size_bytes": len(contents)}],
    }
    calls = []

    def fake_dataset_download(handle, path, output_dir):
        calls.append((handle, path, output_dir))
        target = Path(output_dir) / Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
        return str(target)

    monkeypatch.setitem(
        __import__("sys").modules,
        "kagglehub",
        SimpleNamespace(dataset_download=fake_dataset_download),
    )

    first = dataset_access.download_selected_file(
        "anomalous_action",
        "train/Arrest/01.mp4",
        inventory=inventory,
        cache_root=cache_root,
    )
    second = dataset_access.download_selected_file(
        "anomalous_action",
        "train/Arrest/01.mp4",
        inventory=inventory,
        cache_root=cache_root,
    )

    assert first["cached"] is False
    assert second["cached"] is True
    assert len(calls) == 1
    assert calls[0][0] == "sayantanroy10121999/anomalous-action-detection-dataset/versions/1"
    assert calls[0][1] == "train/Arrest/01.mp4"
    assert Path(first["path"]).read_bytes() == contents
    manifest = json.loads((cache_root / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["selected_files"]) == 1
    assert manifest["selected_files"][0]["dataset_path"] == "train/Arrest/01.mp4"


def test_selective_download_rejects_unlisted_or_unsafe_paths(tmp_path):
    inventory = {
        "dataset_id": "atm_positions",
        "version": 1,
        "files": [{"path": "Dataset_atm/Exiting/1.jpg", "size_bytes": 1}],
    }
    with pytest.raises(ValueError, match="absent"):
        dataset_access.download_selected_file(
            "atm_positions",
            "Dataset_atm/Exiting/2.jpg",
            inventory=inventory,
            cache_root=tmp_path,
        )
    with pytest.raises(ValueError, match="safe relative"):
        dataset_access.download_selected_file(
            "atm_positions",
            "../escape.jpg",
            inventory=inventory,
            cache_root=tmp_path,
        )


def test_selective_download_refuses_archives(tmp_path):
    inventory = {
        "dataset_id": "atm_positions",
        "version": 1,
        "files": [{"path": "Dataset_atm/data.zip", "size_bytes": 100}],
    }

    with pytest.raises(ValueError, match="Archive downloads are disabled"):
        dataset_access.download_selected_file(
            "atm_positions",
            "Dataset_atm/data.zip",
            inventory=inventory,
            cache_root=tmp_path,
        )


def test_cleanup_removes_only_manifested_files(tmp_path):
    cache_root = tmp_path / "cache"
    selected = cache_root / "selected" / "sample.mp4"
    unrelated = cache_root / "keep.txt"
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b"selected")
    unrelated.write_bytes(b"keep")
    marker = dataset_access._completion_marker_path(
        cache_root,
        "xd_violence",
        2,
        "train/Normal/sample.mp4",
    )
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"")
    (cache_root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selected_files": [
                    {
                        "dataset_id": "xd_violence",
                        "version": 2,
                        "dataset_path": "train/Normal/sample.mp4",
                        "cache_path": str(selected),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    removed = dataset_access.cleanup_selected_files(cache_root)

    assert removed == [str(selected)]
    assert not selected.exists()
    assert not marker.exists()
    assert unrelated.read_bytes() == b"keep"
