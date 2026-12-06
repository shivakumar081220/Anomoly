"""Evaluate one saved event-classifier experiment on its held-out test split."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from backend.core.event_classifier_model import build_mc3_model, get_mc3_transform
from training.dataset_access import DATASETS
from training.event_classifier_data import prepare_cached_videos, split_video_records
from training.train_event_classifier import (
    CachedVideoDataset,
    _evaluate,
    _majority_class_baseline,
    _plot_confusion_matrix,
    _small_test_set_warning,
    _write_json,
)


def _read_json(path):
    with Path(path).open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _load_saved_splits(experiment_dir, records, manifest=None):
    if manifest is None:
        manifest = _read_json(experiment_dir / "split_manifest.json")
    if set(manifest) != {"train", "validation", "test"}:
        raise ValueError("Experiment split manifest is incomplete")

    by_identity = {
        (
            record.dataset_id,
            record.dataset_version,
            record.relative_path,
        ): record
        for record in records
    }
    splits = {name: [] for name in manifest}
    assigned_identities = set()
    group_assignments = {}
    for split_name, entries in manifest.items():
        if not isinstance(entries, list):
            raise ValueError("Experiment split manifest contains an invalid split")
        for entry in entries:
            identity = (
                entry.get("dataset_id"),
                entry.get("dataset_version"),
                entry.get("relative_path"),
            )
            record = by_identity.get(identity)
            if record is None:
                raise ValueError("A saved split references a video absent from the validated cache")
            if (
                entry.get("label") != record.label
                or entry.get("source_group") != record.source_group
                or entry.get("sha256") != record.sha256
                or entry.get("split_hint") != record.split_hint
            ):
                raise ValueError("A saved split no longer matches the cached video provenance")
            if identity in assigned_identities:
                raise ValueError("A cached video appears in more than one saved split")
            assigned_identities.add(identity)
            group_key = (record.dataset_id, record.source_group)
            previous_split = group_assignments.get(group_key)
            if previous_split is not None and previous_split != split_name:
                raise ValueError("A source group appears in more than one saved split")
            group_assignments[group_key] = split_name
            splits[split_name].append(record)

    if assigned_identities != set(by_identity):
        raise ValueError("The saved split manifest does not cover the validated video selection")
    return splits


def _create_evaluation_directory(experiment_dir):
    evaluation_root = experiment_dir / "evaluations"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evaluation_dir = evaluation_root / timestamp
    evaluation_dir.mkdir(exist_ok=False)
    return evaluation_dir


def evaluate_event_classifier(experiment_dir, cache_root=None, device_name="auto", batch_size=None):
    experiment_dir = Path(experiment_dir).expanduser().resolve()
    configuration = _read_json(experiment_dir / "experiment_config.json")
    if configuration.get("status") != "completed":
        raise ValueError("Only completed training experiments can be evaluated")
    checkpoint_path = experiment_dir / "best_checkpoint.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("The experiment's best checkpoint is missing")
    split_manifest = _read_json(experiment_dir / "split_manifest.json")
    datasets = configuration.get("datasets")
    if (
        not isinstance(datasets, list)
        or not datasets
        or any(not isinstance(dataset_id, str) for dataset_id in datasets)
        or len(set(datasets)) != len(datasets)
    ):
        raise ValueError("Experiment configuration contains an invalid dataset selection")
    selected_paths = {dataset_id: set() for dataset_id in datasets}
    saved_dataset_versions = {}
    for split_name, entries in split_manifest.items():
        if split_name not in {"train", "validation", "test"} or not isinstance(entries, list):
            raise ValueError("Experiment split manifest is incomplete or invalid")
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or entry.get("dataset_id") not in selected_paths
                or not isinstance(entry.get("relative_path"), str)
            ):
                raise ValueError("Experiment split manifest contains an invalid video entry")
            dataset_id = entry["dataset_id"]
            version = entry.get("dataset_version")
            if (
                isinstance(version, bool)
                or not isinstance(version, int)
                or version < 1
            ):
                raise ValueError("Experiment split manifest contains an invalid dataset version")
            previous_version = saved_dataset_versions.setdefault(dataset_id, version)
            if previous_version != version:
                raise ValueError("An experiment references multiple versions of one dataset")
            selected_paths[dataset_id].add(entry["relative_path"])
    configured_versions = configuration.get("dataset_versions")
    if configured_versions is not None and (
        not isinstance(configured_versions, dict)
        or any(
            configured_versions.get(dataset_id) != version
            for dataset_id, version in saved_dataset_versions.items()
        )
    ):
        raise ValueError("Saved dataset versions differ from the experiment split manifest")
    datasets = sorted(saved_dataset_versions)
    if not datasets:
        raise ValueError("Experiment split manifest contains no saved videos")
    selected_paths = {
        dataset_id: selected_paths[dataset_id]
        for dataset_id in datasets
    }

    selected_records, dataset_report = prepare_cached_videos(
        datasets,
        cache_root=cache_root or configuration["cache_root"],
        clip_frames=configuration["clip_frames"],
        max_videos_per_dataset=configuration["max_videos_per_dataset"],
        max_videos_per_category=configuration["max_videos_per_category"],
        selected_paths=selected_paths,
        dataset_versions=saved_dataset_versions,
    )
    if not dataset_report["is_valid"]:
        raise ValueError("Current cache failed validation; refusing evaluation")
    splits = _load_saved_splits(
        experiment_dir,
        selected_records,
        manifest=split_manifest,
    )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
        raise ValueError("Event-classifier checkpoint metadata is invalid")
    checkpoint_versions = checkpoint.get("dataset_versions")
    if not isinstance(checkpoint_versions, dict) or any(
        checkpoint_versions.get(dataset_id) != version
        for dataset_id, version in saved_dataset_versions.items()
    ):
        raise ValueError("Checkpoint dataset versions differ from the saved test split")
    label_to_index = checkpoint.get("label_to_index")
    if not isinstance(label_to_index, dict) or len(label_to_index) < 2:
        raise ValueError("Checkpoint does not contain a valid label mapping")
    if any(
        not isinstance(label, str)
        or isinstance(index, bool)
        or not isinstance(index, int)
        or label.partition("::")[0] not in DATASETS
        or not label.partition("::")[2].strip()
        for label, index in label_to_index.items()
    ):
        raise ValueError("Checkpoint contains an invalid event label mapping")
    labels = [
        label
        for label, _index in sorted(label_to_index.items(), key=lambda item: item[1])
    ]
    if (
        len(set(labels)) != len(labels)
        or set(label_to_index.values()) != set(range(len(labels)))
    ):
        raise ValueError("Checkpoint label indexes are not contiguous")
    if labels != configuration.get("label_to_index_order"):
        raise ValueError("Checkpoint labels differ from the experiment configuration")

    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be one of: auto, cpu, cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available() else
        "cpu" if device_name == "auto" else device_name
    )
    effective_batch_size = batch_size or configuration["batch_size"]
    if (
        isinstance(effective_batch_size, bool)
        or not isinstance(effective_batch_size, int)
        or effective_batch_size < 1
    ):
        raise ValueError("Batch size must be a positive integer")
    transform = get_mc3_transform(resolution=configuration["resolution"])
    test_dataset = CachedVideoDataset(
        splits["test"],
        label_to_index,
        transform,
        clip_frames=configuration["clip_frames"],
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = build_mc3_model(len(labels))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    class_weights = checkpoint.get("training_config", {}).get("class_weights")
    if class_weights is None or len(class_weights) != len(labels):
        loss_function = torch.nn.CrossEntropyLoss()
    else:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        if not torch.isfinite(weight_tensor).all() or torch.any(weight_tensor <= 0):
            raise ValueError("Checkpoint class weights are invalid")
        loss_function = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    test_metrics = _evaluate(
        model,
        test_loader,
        loss_function,
        device,
        labels,
    )
    majority_baseline = _majority_class_baseline(
        [label_to_index[record.label] for record in splits["train"]],
        [label_to_index[record.label] for record in splits["test"]],
        len(labels),
        labels,
    )
    warning = _small_test_set_warning(test_metrics)
    evaluation_dir = _create_evaluation_directory(experiment_dir)
    metrics = {
        "evaluation_type": "held_out_test_only",
        "experiment_directory": str(experiment_dir),
        "checkpoint": str(checkpoint_path),
        "model_version": checkpoint.get("model_version"),
        "dataset_versions": checkpoint.get("dataset_versions", {}),
        "label_to_index": label_to_index,
        "device": str(device),
        "sample_count": test_metrics["sample_count"],
        "test": test_metrics,
        "majority_class_baseline": majority_baseline,
        "test_set_warning": warning,
        "test_set_is_small": warning is not None,
    }
    _write_json(evaluation_dir / "metrics.json", metrics)
    _write_json(
        evaluation_dir / "classification_report.json",
        test_metrics["classification_report"],
    )
    _plot_confusion_matrix(
        evaluation_dir / "confusion_matrix.png",
        test_metrics["confusion_matrix"],
        labels,
    )
    return {
        "evaluation_directory": str(evaluation_dir),
        "metrics": metrics,
        "warning": warning,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a saved event-classifier checkpoint on its held-out test split. "
            "No dataset retrieval or training is performed."
        )
    )
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)
    try:
        result = evaluate_event_classifier(
            args.experiment_dir,
            cache_root=args.cache_dir,
            device_name=args.device,
            batch_size=args.batch_size,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, "error: {}\n".format(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
