import hashlib
import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from backend.services import event_classification_service
from training import dataset_access
from training.event_classifier_data import (
    VideoRecord,
    adapt_video_path,
    collect_cached_videos,
    prepare_cached_videos,
    split_video_records,
)
from training.evaluate_event_classifier import evaluate_event_classifier
from training.train_event_classifier import (
    _calculate_class_weights,
    _classification_metrics,
    _majority_class_baseline,
    _validate_checkpoint_destination,
    _write_checkpoint,
    train_event_classifier,
)

training_module = importlib.import_module("training.train_event_classifier")
evaluation_module = importlib.import_module("training.evaluate_event_classifier")


def _record(dataset_id, label, group, split_hint=None, relative_path=None):
    return VideoRecord(
        path="sample.mp4",
        relative_path=relative_path or "{}.mp4".format(group),
        dataset_id=dataset_id,
        dataset_version=1,
        label=label,
        source_group=group,
        split_hint=split_hint,
    )


def _synthetic_video(path, brightness_offset=0):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (32, 24),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoding is unavailable")
    for frame_index in range(20):
        value = (frame_index * 10 + brightness_offset) % 256
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    return path


def test_adapters_keep_dataset_specific_labels_and_source_splits(tmp_path):
    atm = adapt_video_path(
        "atm_positions",
        1,
        "Dataset_atm/Suspicious/vids/Suspicious2.mp4",
        tmp_path / "atm.mp4",
        "atm-hash",
    )
    aad = adapt_video_path(
        "anomalous_action",
        1,
        "Ano-AAD/normal class - normal videos/Normal Videos/17.mp4",
        tmp_path / "aad.mp4",
        "aad-hash",
    )
    xd = adapt_video_path(
        "xd_violence",
        2,
        "train/Explosion/Explosion_v=Gm73TwtUyGY___1_label_G-0-0.mp4",
        tmp_path / "xd.mp4",
        "xd-hash",
    )

    assert atm.label == "atm_positions::Suspicious"
    assert aad.label == "anomalous_action::Normal"
    assert xd.label == "xd_violence::Explosion"
    assert xd.split_hint == "train"
    assert xd.source_group == "Gm73TwtUyGY"
    assert len({atm.label, aad.label, xd.label}) == 3


def test_cache_adapter_reads_only_manifested_individual_videos(tmp_path):
    cache_root = tmp_path / "external"
    relative_path = "Dataset_atm/Suspicious/vids/Suspicious2.mp4"
    contents = b"selected video"
    inventory = {
        "dataset_id": "atm_positions",
        "handle": dataset_access.DATASETS["atm_positions"]["handle"],
        "version": 1,
        "files": [
            {"path": relative_path, "size_bytes": len(contents)},
            {"path": "Dataset_atm/new_coords.csv", "size_bytes": 100},
        ],
    }
    inventory_path = cache_root / "metadata" / "atm_positions-v1.json"
    inventory_path.parent.mkdir(parents=True)
    inventory_path.write_text(json.dumps(inventory), encoding="utf-8")

    selected_root = cache_root / "selected" / "atm_positions" / "v1"
    video_path = selected_root / Path(relative_path)
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(contents)
    unselected_path = selected_root / "Dataset_atm" / "Suspicious" / "vids" / "not-listed.mp4"
    unselected_path.write_bytes(b"not in manifest")
    (cache_root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selected_files": [
                    {
                        "dataset_id": "atm_positions",
                        "version": 1,
                        "dataset_path": relative_path,
                        "cache_path": str(video_path),
                        "sha256": hashlib.sha256(contents).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    records = collect_cached_videos(["atm_positions"], cache_root=cache_root)

    assert len(records) == 1
    assert records[0].relative_path == relative_path
    assert Path(records[0].path) == video_path


def test_group_splits_are_reproducible_and_keep_sources_together():
    records = []
    for label in ("anomalous_action::Attack", "anomalous_action::Fighting"):
        for group_index in range(5):
            records.append(
                _record(
                    "anomalous_action",
                    label,
                    "{}-{}".format(label, group_index),
                    relative_path="{}-{}.mp4".format(label, group_index),
                )
            )
        records.append(
            _record(
                "anomalous_action",
                label,
                "{}-0".format(label),
                relative_path="duplicate-{}.mp4".format(label),
            )
        )

    first = split_video_records(records, seed=7)
    second = split_video_records(records, seed=7)

    assert {
        split: [record.relative_path for record in values]
        for split, values in first.items()
    } == {
        split: [record.relative_path for record in values]
        for split, values in second.items()
    }
    group_splits = {}
    for split, split_records in first.items():
        for record in split_records:
            key = (record.dataset_id, record.source_group)
            assert key not in group_splits or group_splits[key] == split
            group_splits[key] = split


def test_official_xd_test_partition_is_preserved():
    records = []
    for class_name in ("Explosion", "Normal"):
        label = "xd_violence::{}".format(class_name)
        for group_index in range(4):
            records.append(
                _record(
                    "xd_violence",
                    label,
                    "{}-train-{}".format(class_name, group_index),
                    "train",
                )
            )
        records.append(
            _record(
                "xd_violence",
                label,
                "{}-test".format(class_name),
                "test",
            )
        )

    splits = split_video_records(records, seed=19)

    assert all(record.split_hint == "test" for record in splits["test"])
    assert all(record.split_hint == "train" for record in splits["train"])
    assert all(record.split_hint == "train" for record in splits["validation"])


def test_split_rejects_insufficient_independent_sources():
    records = [
        _record("atm_positions", "atm_positions::Normal", "source-1"),
        _record("atm_positions", "atm_positions::Normal", "source-2"),
    ]

    with pytest.raises(ValueError, match="at least three independent"):
        split_video_records(records)


def test_classification_metrics_include_macro_scores_and_confusion_matrix():
    metrics = _classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["precision_macro"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert metrics["recall_macro"] == pytest.approx((0.5 + 1.0) / 2)


def test_event_checkpoint_loading_restores_labels_and_versions(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "event.pt"
    model = torch.nn.Linear(2, 2)
    payload = {
        "schema_version": 1,
        "model_version": "test-event-v1",
        "model_state_dict": model.state_dict(),
        "label_to_index": {"anomalous_action::Attack": 0, "xd_violence::Explosion": 1},
        "dataset_versions": {"anomalous_action": 1, "xd_violence": 2},
    }
    _write_checkpoint(checkpoint_path, payload)
    monkeypatch.setattr(
        event_classification_service,
        "build_mc3_model",
        lambda _class_count: torch.nn.Linear(2, 2),
    )
    monkeypatch.setattr(
        event_classification_service,
        "get_mc3_transform",
        lambda resolution=112: lambda clip: clip,
    )
    event_classification_service._load_classifier.cache_clear()
    try:
        loaded = event_classification_service._load_classifier(
            str(checkpoint_path),
            "cpu",
            checkpoint_path.stat().st_mtime_ns,
        )
    finally:
        event_classification_service._load_classifier.cache_clear()

    assert loaded[1] == ("anomalous_action::Attack", "xd_violence::Explosion")
    assert loaded[4] == "test-event-v1"
    assert loaded[5] == {"anomalous_action": 1, "xd_violence": 2}


def test_event_checkpoint_with_unsupported_label_is_rejected(tmp_path):
    checkpoint_path = tmp_path / "unsupported-labels.pt"
    model = torch.nn.Linear(2, 2)
    _write_checkpoint(
        checkpoint_path,
        {
            "schema_version": 1,
            "model_version": "test-event-v1",
            "model_state_dict": model.state_dict(),
            "label_to_index": {"unknown_dataset::Event": 0, "xd_violence::Normal": 1},
            "dataset_versions": {"unknown_dataset": 1, "xd_violence": 2},
        },
    )
    event_classification_service._load_classifier.cache_clear()

    with pytest.raises(ValueError, match="unsupported class"):
        event_classification_service._load_classifier(
            str(checkpoint_path),
            "cpu",
            checkpoint_path.stat().st_mtime_ns,
        )


def test_event_classifier_marks_low_confidence_unclassified(tmp_path, monkeypatch):
    video_path = _synthetic_video(tmp_path / "sample.mp4")
    weights_path = tmp_path / "event.pt"
    weights_path.write_bytes(b"mocked checkpoint")

    class UniformClassifier:
        def __call__(self, _batch):
            return torch.zeros(1, 2)

    def fake_transform(clip):
        assert tuple(clip.shape) == (16, 3, 24, 32)
        return torch.zeros(3, 16, 112, 112)

    monkeypatch.setattr(
        event_classification_service,
        "_load_classifier",
        lambda *_args: (
            UniformClassifier(),
            ("anomalous_action::Attack", "xd_violence::Explosion"),
            fake_transform,
            "cpu",
            "test-event-v1",
            {"anomalous_action": 1},
        ),
    )
    scores = np.zeros(32)
    scores[16] = 0.9

    result = event_classification_service.classify_event(
        str(video_path),
        scores,
        0.5,
        True,
        config={
            "EVENT_CLASSIFIER_CHECKPOINT_PATH": str(weights_path),
            "EVENT_CLASSIFIER_MIN_CONFIDENCE": 0.7,
        },
    )

    assert result["status"] == "unclassified"
    assert result["event_category"] is None
    assert result["confidence"] == pytest.approx(0.5)
    assert result["model_version"] == "test-event-v1"


def test_event_classifier_returns_event_and_dataset_version_for_confident_score(
    tmp_path,
    monkeypatch,
):
    video_path = _synthetic_video(tmp_path / "sample.mp4")
    weights_path = tmp_path / "event.pt"
    weights_path.write_bytes(b"mocked checkpoint")

    class ConfidentClassifier:
        def __call__(self, _batch):
            return torch.tensor([[0.0, 5.0]])

    monkeypatch.setattr(
        event_classification_service,
        "_load_classifier",
        lambda *_args: (
            ConfidentClassifier(),
            ("anomalous_action::Attack", "xd_violence::Explosion"),
            lambda _clip: torch.zeros(3, 16, 112, 112),
            "cpu",
            "test-event-v1",
            {"xd_violence": 2},
        ),
    )
    scores = np.zeros(32)
    scores[16] = 0.9

    result = event_classification_service.classify_event(
        str(video_path),
        scores,
        0.5,
        True,
        config={
            "EVENT_CLASSIFIER_CHECKPOINT_PATH": str(weights_path),
            "EVENT_CLASSIFIER_MIN_CONFIDENCE": 0.7,
        },
    )

    assert result["status"] == "classified"
    assert result["event_category"] == "xd_violence::Explosion"
    assert result["confidence"] > 0.7
    assert result["dataset_versions"] == {"xd_violence": 2}
    assert result["segment_index"] == 16


def test_missing_or_corrupt_event_checkpoint_is_unclassified(tmp_path, monkeypatch):
    video_path = _synthetic_video(tmp_path / "sample.mp4")
    scores = np.full(32, 0.8)
    missing = event_classification_service.classify_event(
        str(video_path),
        scores,
        0.5,
        True,
        config={"EVENT_CLASSIFIER_CHECKPOINT_PATH": ""},
    )
    assert missing["status"] == "unclassified"
    assert missing["event_category"] is None

    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"not a checkpoint")
    event_classification_service._load_classifier.cache_clear()
    corrupt = event_classification_service.classify_event(
        str(video_path),
        scores,
        0.5,
        True,
        config={"EVENT_CLASSIFIER_CHECKPOINT_PATH": str(corrupt_path)},
    )
    assert corrupt["status"] == "unclassified"
    assert corrupt["event_category"] is None


def test_event_checkpoint_cannot_overwrite_existing_models():
    from backend.config import Config

    with pytest.raises(ValueError, match="must not overwrite"):
        _validate_checkpoint_destination(Config.DETECTOR_WEIGHTS_PATH, None)


def _write_video_inventory(cache_root, dataset_id, relative_paths, video_bytes):
    version = 1 if dataset_id != "xd_violence" else 2
    files = []
    selected_files = []
    for relative_path, contents in zip(relative_paths, video_bytes):
        files.append({"path": relative_path, "size_bytes": len(contents)})
        local_path = (
            cache_root
            / "selected"
            / dataset_id
            / "v{}".format(version)
            / Path(relative_path)
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(contents)
        selected_files.append(
            {
                "dataset_id": dataset_id,
                "version": version,
                "dataset_path": relative_path,
                "cache_path": str(local_path),
                "size_bytes": len(contents),
                "sha256": hashlib.sha256(contents).hexdigest(),
            }
        )
    metadata_dir = cache_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "{}-v{}.json".format(dataset_id, version)).write_text(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "handle": dataset_access.DATASETS[dataset_id]["handle"],
                "version": version,
                "license": "Unknown",
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    (cache_root / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "selected_files": selected_files}),
        encoding="utf-8",
    )
    return selected_files


def test_preparation_deduplicates_identical_videos_and_reports_class_counts(tmp_path):
    cache_root = tmp_path / "external"
    video_path = _synthetic_video(tmp_path / "source.mp4")
    contents = video_path.read_bytes()
    paths = [
        "Dataset_atm/Suspicious/vids/Suspicious1.mp4",
        "Dataset_atm/Suspicious/vids/Suspicious2.mp4",
    ]
    _write_video_inventory(cache_root, "atm_positions", paths, [contents, contents])

    records, report = prepare_cached_videos(
        ["atm_positions"],
        cache_root=cache_root,
        clip_frames=4,
    )

    assert report["is_valid"] is True
    assert len(records) == 1
    assert report["datasets"]["atm_positions"]["class_counts"] == {
        "atm_positions::Suspicious": 1
    }
    assert len(report["duplicate_files"]) == 1
    assert report["duplicate_files"][0]["sha256"] == records[0].sha256


def test_preparation_uses_saved_paths_and_exact_dataset_version(tmp_path):
    cache_root = tmp_path / "external"
    first_video = _synthetic_video(tmp_path / "first.mp4")
    extra_video = _synthetic_video(tmp_path / "extra.mp4", brightness_offset=80)
    selected_path = "Dataset_atm/Suspicious/vids/Suspicious1.mp4"
    added_path = "Dataset_atm/Suspicious/vids/Suspicious2.mp4"
    _write_video_inventory(
        cache_root,
        "atm_positions",
        [selected_path, added_path],
        [first_video.read_bytes(), extra_video.read_bytes()],
    )
    latest_inventory_path = cache_root / "metadata" / "atm_positions-v2.json"
    latest_inventory_path.write_text(
        json.dumps(
            {
                "dataset_id": "atm_positions",
                "handle": dataset_access.DATASETS["atm_positions"]["handle"],
                "version": 2,
                "license": "Unknown",
                "files": [
                    {"path": selected_path, "size_bytes": first_video.stat().st_size},
                    {"path": added_path, "size_bytes": extra_video.stat().st_size},
                ],
            }
        ),
        encoding="utf-8",
    )

    records, report = prepare_cached_videos(
        ["atm_positions"],
        cache_root=cache_root,
        clip_frames=4,
        selected_paths={"atm_positions": {selected_path}},
        dataset_versions={"atm_positions": 1},
    )

    assert report["is_valid"] is True
    assert report["datasets"]["atm_positions"]["version"] == 1
    assert report["datasets"]["atm_positions"]["selected_file_count"] == 1
    assert report["datasets"]["atm_positions"]["valid_video_count"] == 1
    assert [record.relative_path for record in records] == [selected_path]

    (cache_root / "metadata" / "atm_positions-v1.json").unlink()
    _records, missing_version_report = prepare_cached_videos(
        ["atm_positions"],
        cache_root=cache_root,
        clip_frames=4,
        selected_paths={"atm_positions": {selected_path}},
        dataset_versions={"atm_positions": 1},
    )
    assert missing_version_report["is_valid"] is False
    assert any(
        error["type"] == "inventory_error"
        and "version 1" in error["message"]
        for error in missing_version_report["errors"]
    )


def test_preparation_reports_corrupt_videos_and_unknown_labels(tmp_path):
    cache_root = tmp_path / "external"
    corrupt_path = "Dataset_atm/Suspicious/vids/broken.mp4"
    unknown_path = "Dataset_atm/Unlisted/vids/unknown.mp4"
    _write_video_inventory(
        cache_root,
        "atm_positions",
        [corrupt_path, unknown_path],
        [b"not a video", b"unlabeled video"],
    )

    records, report = prepare_cached_videos(
        ["atm_positions"],
        cache_root=cache_root,
        clip_frames=4,
    )

    assert records == []
    assert report["is_valid"] is False
    messages = [item.get("message", "") for item in report["errors"]]
    assert any("no recognized dataset label" in message for message in messages)
    assert any(item["type"] == "unreadable_video" for item in report["errors"])


def test_preparation_reports_unsupported_selected_formats(tmp_path):
    cache_root = tmp_path / "external"
    relative_path = "Dataset_atm/Suspicious/vids/sample.flv"
    _write_video_inventory(cache_root, "atm_positions", [relative_path], [b"unsupported"])

    records, report = prepare_cached_videos(
        ["atm_positions"],
        cache_root=cache_root,
    )

    assert records == []
    assert report["is_valid"] is False
    assert any(item["type"] == "unsupported_format" for item in report["errors"])


def test_class_weight_calculation_and_majority_baseline_metrics():
    weights = _calculate_class_weights([3, 1])
    assert weights.tolist() == pytest.approx([2 / 3, 2.0])

    baseline = _majority_class_baseline(
        [0, 0, 0, 1],
        [0, 1, 1],
        2,
        ["source_a::Attack", "source_b::Explosion"],
    )
    assert baseline["majority_class"] == "source_a::Attack"
    assert baseline["metrics"]["accuracy"] == pytest.approx(1 / 3)
    assert baseline["metrics"]["f1_weighted"] == pytest.approx(1 / 6)


def test_preparation_rejects_tampered_manifest_hash(tmp_path):
    cache_root = tmp_path / "external"
    relative_path = "Dataset_atm/Suspicious/vids/sample.mp4"
    selected = _write_video_inventory(
        cache_root,
        "atm_positions",
        [relative_path],
        [b"sample bytes"],
    )
    selected[0]["sha256"] = "0" * 64
    (cache_root / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "selected_files": selected}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="SHA-256"):
        collect_cached_videos(["atm_positions"], cache_root=cache_root)


def _toy_training_records():
    records = []
    for label in ("anomalous_action::Attack", "anomalous_action::Normal"):
        for index in range(5):
            records.append(
                VideoRecord(
                    path="{}-{}.mp4".format(label, index),
                    relative_path="{}-{}.mp4".format(label, index),
                    dataset_id="anomalous_action",
                    dataset_version=1,
                    label=label,
                    source_group="{}-{}".format(label, index),
                    sha256="test-only-{}-{}".format(label, index),
                )
            )
    return records


class _TinyVideoModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(1, 2)

    def forward(self, videos):
        features = videos.float().mean(dim=(1, 2, 3, 4)).unsqueeze(1)
        return self.fc(features)


def test_training_is_reproducible_and_evaluation_uses_saved_test_split(
    monkeypatch,
    tmp_path,
):
    # These deterministic labels and clips are test fixtures, not dataset annotations.
    records = _toy_training_records()
    preparation_report = {
        "schema_version": 1,
        "is_valid": True,
        "datasets": {"anomalous_action": {"version": 1, "declared_license": "CC BY-NC-SA 4.0"}},
    }
    monkeypatch.setattr(
        training_module,
        "prepare_cached_videos",
        lambda *_args, **_kwargs: (records, preparation_report),
    )
    monkeypatch.setattr(
        training_module,
        "_read_video_clip",
        lambda path, frames: np.full(
            (frames, 4, 4, 3),
            220 if "Normal" in str(path) else 30,
            dtype=np.uint8,
        ),
    )
    monkeypatch.setattr(
        training_module,
        "get_mc3_transform",
        lambda resolution=112: lambda clip: clip.float() / 255.0,
    )
    monkeypatch.setattr(training_module, "build_mc3_model", lambda _classes: _TinyVideoModel())
    monkeypatch.setattr(training_module, "_load_backbone_weights", lambda *_args: None)

    init_weights = tmp_path / "kinetics-checkpoint.pth"
    init_weights.write_bytes(b"test-only-pretrained-weight-placeholder")
    cache_root = tmp_path / "external-cache"
    experiment_root = tmp_path / "experiments"
    acknowledgements = {"confirm_noncommercial_use": True}

    def run_experiment(name):
        return train_event_classifier(
            ["anomalous_action"],
            cache_root=cache_root,
            init_weights_path=init_weights,
            batch_size=2,
            epochs=2,
            seed=17,
            experiment_root=experiment_root,
            experiment_name=name,
            unfreeze_layers="all",
            device_name="cpu",
            mixed_precision="off",
            early_stopping_patience=2,
            scheduler_patience=1,
            license_acknowledgements=acknowledgements,
        )

    first = run_experiment("reproducible-run-one")
    first_checkpoint = torch.load(first["checkpoint_path"], map_location="cpu", weights_only=True)
    metrics_before_evaluation = Path(first["experiment_directory"], "metrics.json").read_text(
        encoding="utf-8"
    )
    second = run_experiment("reproducible-run-two")
    second_checkpoint = torch.load(second["checkpoint_path"], map_location="cpu", weights_only=True)

    for key, tensor in first_checkpoint["model_state_dict"].items():
        assert torch.equal(tensor, second_checkpoint["model_state_dict"][key])
    assert first["history"] == second["history"]
    assert (Path(first["experiment_directory"]) / "training_curves.png").is_file()
    assert (Path(first["experiment_directory"]) / "confusion_matrix.png").is_file()
    assert (Path(first["experiment_directory"]) / "classification_report.json").is_file()
    assert first["metrics"]["test_set_is_small"] is True

    evaluation_filters = {}

    def prepare_saved_selection(_dataset_ids, **kwargs):
        evaluation_filters.update(kwargs)
        saved_paths = kwargs["selected_paths"]["anomalous_action"]
        return [
            record
            for record in records
            if record.relative_path in saved_paths
        ], preparation_report

    monkeypatch.setattr(
        evaluation_module,
        "prepare_cached_videos",
        prepare_saved_selection,
    )
    monkeypatch.setattr(
        evaluation_module,
        "get_mc3_transform",
        lambda resolution=112: lambda clip: clip.float() / 255.0,
    )
    monkeypatch.setattr(
        evaluation_module,
        "build_mc3_model",
        lambda _classes: _TinyVideoModel(),
    )
    evaluated = evaluate_event_classifier(
        first["experiment_directory"],
        cache_root=cache_root,
        device_name="cpu",
    )

    assert evaluated["metrics"]["evaluation_type"] == "held_out_test_only"
    assert evaluated["metrics"]["test"]["sample_count"] == 2
    assert evaluated["metrics"]["majority_class_baseline"]["metrics"]["sample_count"] == 2
    assert evaluation_filters["dataset_versions"] == {"anomalous_action": 1}
    assert evaluation_filters["selected_paths"] == {
        "anomalous_action": {record.relative_path for record in records}
    }
    assert Path(evaluated["evaluation_directory"], "confusion_matrix.png").is_file()
    assert Path(first["experiment_directory"], "metrics.json").read_text(
        encoding="utf-8"
    ) == metrics_before_evaluation


def test_training_requires_license_acknowledgement_before_model_creation(
    monkeypatch,
    tmp_path,
):
    records = _toy_training_records()
    monkeypatch.setattr(
        training_module,
        "prepare_cached_videos",
        lambda *_args, **_kwargs: (
            records,
            {
                "schema_version": 1,
                "is_valid": True,
                "datasets": {"anomalous_action": {"version": 1, "declared_license": "CC BY-NC-SA 4.0"}},
            },
        ),
    )
    model_created = []
    monkeypatch.setattr(
        training_module,
        "build_mc3_model",
        lambda *_args: model_created.append(True),
    )

    with pytest.raises(PermissionError, match="Manual license acknowledgment"):
        train_event_classifier(
            ["anomalous_action"],
            cache_root=tmp_path / "external-cache",
            init_weights_path=tmp_path / "unused.pth",
            experiment_root=tmp_path / "experiments",
            experiment_name="license-gate",
        )

    assert model_created == []
    configuration = json.loads(
        (tmp_path / "experiments" / "license-gate" / "experiment_config.json").read_text(
            encoding="utf-8"
        )
    )
    assert configuration["status"] == "license_acknowledgement_required"


def test_checkpoint_writer_refuses_to_overwrite_existing_files(tmp_path):
    checkpoint_path = tmp_path / "best.pt"
    _write_checkpoint(checkpoint_path, {"state": torch.tensor([1])})

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _write_checkpoint(checkpoint_path, {"state": torch.tensor([2])})
