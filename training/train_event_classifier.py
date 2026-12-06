"""Reproducible, license-gated MC3-18 event-classifier experiments."""

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import tempfile
from collections import Counter

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from backend.config import Config
from backend.core.event_classifier_model import build_mc3_model, get_mc3_transform
from training.dataset_access import DATASETS, get_cache_root
from training.event_classifier_data import (
    VideoRecord,
    prepare_cached_videos,
    split_video_records,
)


MODEL_VERSION = "anomoly-event-mc3-18-v1"
DEFAULT_CLIP_FRAMES = 16
ALLOWED_UNFREEZE_LAYERS = {
    "fc",
    "conv1",
    "bn1",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
}
LICENSE_ACKNOWLEDGEMENTS = {
    "anomalous_action": (
        "confirm_noncommercial_use",
        "Ano-AAD is listed as CC BY-NC-SA 4.0; confirm noncommercial use and attribution."
    ),
    "atm_positions": (
        "confirm_atm_license_review",
        "ATM metadata and its description report different licenses; review terms."
    ),
    "xd_violence": (
        "confirm_xd_license_review",
        "XD-Violence is listed with an Unknown license; review permissions before training."
    ),
}


def _read_video_clip(video_path, num_frames=DEFAULT_CLIP_FRAMES):
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError("Clip frame count must be a positive integer")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Could not decode selected video: {}".format(video_path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 1:
        capture.release()
        raise ValueError("Selected video contains no decodable frames: {}".format(video_path))

    frame_indices = np.linspace(0, frame_count - 1, num_frames).round().astype(int)
    frames = []
    try:
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            has_frame, frame = capture.read()
            if not has_frame or frame is None or frame.size == 0:
                raise ValueError(
                    "Could not read frame {} from {}".format(frame_index, video_path)
                )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    except cv2.error as error:
        raise ValueError("OpenCV failed while reading {}".format(video_path)) from error
    finally:
        capture.release()
    return np.stack(frames, axis=0)


class CachedVideoDataset(Dataset):
    def __init__(
        self,
        records,
        label_to_index,
        transform,
        clip_frames=DEFAULT_CLIP_FRAMES,
        augment=False,
    ):
        self.records = tuple(records)
        self.label_to_index = label_to_index
        self.transform = transform
        self.clip_frames = clip_frames
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        clip = _read_video_clip(record.path, self.clip_frames)
        if self.augment:
            # One mild color adjustment per clip keeps temporal appearance consistent.
            contrast = random.uniform(0.9, 1.1)
            brightness = random.uniform(-8.0, 8.0)
            clip = np.clip(
                clip.astype(np.float32) * contrast + brightness,
                0,
                255,
            ).astype(np.uint8)
        clip_tensor = torch.from_numpy(clip).permute(0, 3, 1, 2).contiguous()
        return self.transform(clip_tensor), self.label_to_index[record.label]


def _classification_metrics(targets, predictions, class_count, class_names=None):
    if len(targets) != len(predictions):
        raise ValueError("Targets and predictions must have equal lengths")
    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count < 1:
        raise ValueError("Class count must be a positive integer")
    if class_names is None:
        class_names = [str(index) for index in range(class_count)]
    if len(class_names) != class_count:
        raise ValueError("Class names must match the class count")

    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        target = int(target)
        prediction = int(prediction)
        if not 0 <= target < class_count or not 0 <= prediction < class_count:
            raise ValueError("A target or prediction is outside the configured class range")
        confusion[target, prediction] += 1

    true_positive = np.diag(confusion).astype(np.float64)
    predicted_count = confusion.sum(axis=0).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    total = int(confusion.sum())
    macro_precision = float(precision.mean())
    macro_recall = float(recall.mean())
    macro_f1 = float(f1.mean())
    weighted_precision = float(np.average(precision, weights=support)) if total else 0.0
    weighted_recall = float(np.average(recall, weights=support)) if total else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if total else 0.0
    per_class = {
        class_names[index]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index in range(class_count)
    }
    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "precision_macro": macro_precision,
        "recall_macro": macro_recall,
        "f1_macro": macro_f1,
        "precision_weighted": weighted_precision,
        "recall_weighted": weighted_recall,
        "f1_weighted": weighted_f1,
        "confusion_matrix": confusion.tolist(),
        "support_per_class": support.astype(int).tolist(),
        "classification_report": {
            "per_class": per_class,
            "macro_avg": {
                "precision": macro_precision,
                "recall": macro_recall,
                "f1": macro_f1,
            },
            "weighted_avg": {
                "precision": weighted_precision,
                "recall": weighted_recall,
                "f1": weighted_f1,
            },
            "accuracy": float(true_positive.sum() / total) if total else 0.0,
            "total_support": total,
        },
    }


def _calculate_class_weights(class_counts):
    counts = np.asarray(class_counts, dtype=np.int64)
    if counts.ndim != 1 or counts.size < 2 or np.any(counts <= 0):
        raise ValueError("Every event class must have at least one training sample")
    weights = counts.sum() / (counts.size * counts.astype(np.float64))
    return weights.astype(np.float32)


def _majority_class_baseline(train_targets, test_targets, class_count, class_names):
    if not train_targets:
        raise ValueError("Majority baseline requires training labels")
    counts = np.bincount(train_targets, minlength=class_count)
    majority_class = int(np.argmax(counts))
    predictions = [majority_class] * len(test_targets)
    metrics = _classification_metrics(
        test_targets,
        predictions,
        class_count,
        class_names=class_names,
    )
    metrics["sample_count"] = len(test_targets)
    return {
        "majority_class": class_names[majority_class],
        "training_class_counts": counts.astype(int).tolist(),
        "metrics": metrics,
    }


def _evaluate(model, data_loader, loss_function, device, class_names, amp_enabled=False):
    model.eval()
    total_loss = 0.0
    targets = []
    predictions = []
    with torch.no_grad():
        for videos, labels in data_loader:
            videos = videos.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else contextlib.nullcontext()
            )
            with autocast:
                logits = model(videos)
                loss = loss_function(logits, labels)
            total_loss += float(loss.item()) * labels.shape[0]
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
    metrics = _classification_metrics(
        targets,
        predictions,
        len(class_names),
        class_names=class_names,
    )
    metrics["loss"] = total_loss / len(targets) if targets else 0.0
    metrics["sample_count"] = len(targets)
    return metrics


def _load_backbone_weights(model, weights_path):
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError("Kinetics checkpoint must contain a state dictionary")

    state_dict = {}
    for key, value in state.items():
        normalized_key = key[7:] if key.startswith("module.") else key
        if not normalized_key.startswith("fc."):
            state_dict[normalized_key] = value
    incompatible = model.load_state_dict(state_dict, strict=False)
    invalid_missing = [
        key for key in incompatible.missing_keys if not key.startswith("fc.")
    ]
    if invalid_missing or incompatible.unexpected_keys:
        raise ValueError(
            "Kinetics checkpoint does not match MC3-18: missing={}, unexpected={}".format(
                invalid_missing,
                incompatible.unexpected_keys,
            )
        )


def _configure_trainable_layers(model, unfreeze_layers):
    if isinstance(unfreeze_layers, str):
        requested = {
            layer.strip()
            for layer in unfreeze_layers.split(",")
            if layer.strip()
        }
    else:
        requested = set(unfreeze_layers)
    if "all" in requested:
        if len(requested) != 1:
            raise ValueError("'all' cannot be combined with named layers")
        for parameter in model.parameters():
            parameter.requires_grad = True
        return ["all"]
    invalid = requested - ALLOWED_UNFREEZE_LAYERS
    if invalid:
        raise ValueError("Unsupported MC3-18 layer name: {}".format(sorted(invalid)[0]))

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    for layer_name in requested:
        layer = getattr(model, layer_name, None)
        if layer is None:
            raise ValueError("MC3-18 model does not expose layer {}".format(layer_name))
        for parameter in layer.parameters():
            parameter.requires_grad = True
    return ["fc"] + sorted(requested - {"fc"})


def _keep_frozen_batch_norms_in_eval(model, trainable_layers):
    if "all" in trainable_layers:
        return
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            root_layer = module_name.split(".", 1)[0]
            if root_layer not in trainable_layers:
                module.eval()


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_device(device_name):
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be one of: auto, cpu, cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def _resolve_amp_policy(policy, device):
    if policy not in {"auto", "on", "off"}:
        raise ValueError("Mixed precision must be one of: auto, on, off")
    if policy == "on" and device.type != "cuda":
        raise ValueError("Mixed precision is supported only on CUDA for this trainer")
    return device.type == "cuda" and policy != "off"


def _make_grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _write_json(path, payload, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError("Refusing to overwrite experiment artifact: {}".format(path))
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


def _write_checkpoint(path, payload, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError("Refusing to overwrite model checkpoint: {}".format(path))
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def _validate_checkpoint_destination(checkpoint_path, init_weights_path):
    destination = Path(checkpoint_path).expanduser().resolve()
    protected_paths = (
        Config.C3D_WEIGHTS_PATH,
        Config.DETECTOR_WEIGHTS_PATH,
        Config.ACTIVITY_CLASSIFIER_WEIGHTS_PATH,
        init_weights_path,
    )
    for protected_path in protected_paths:
        if protected_path and destination == Path(protected_path).expanduser().resolve():
            raise ValueError("Event-classifier checkpoint must not overwrite an existing model")
    return destination


def _license_acknowledgement_report(dataset_ids, acknowledgements):
    acknowledgements = acknowledgements or {}
    report = {}
    missing = []
    for dataset_id in sorted(dataset_ids):
        required = LICENSE_ACKNOWLEDGEMENTS.get(dataset_id)
        if required is None:
            report[dataset_id] = {"acknowledgement_required": False, "acknowledged": True}
            continue
        flag_name, reason = required
        acknowledged = acknowledgements.get(flag_name) is True
        report[dataset_id] = {
            "acknowledgement_required": True,
            "acknowledged": acknowledged,
            "acknowledgement_flag": flag_name,
            "review_note": reason,
        }
        if not acknowledged:
            missing.append(dataset_id)
    if missing:
        raise PermissionError(
            "Manual license acknowledgment is required before training: {}".format(
                ", ".join(missing)
            )
        )
    return report


def _create_experiment_directory(experiment_root, experiment_name, dataset_ids):
    root = Path(experiment_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if experiment_name is None:
        dataset_slug = "-".join(sorted(dataset_ids))
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        experiment_name = "{}-{}-mc3".format(timestamp, dataset_slug)
    if (
        not isinstance(experiment_name, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", experiment_name)
    ):
        raise ValueError("Experiment name may contain only letters, digits, dot, dash, and underscore")
    experiment_dir = root / experiment_name
    experiment_dir.mkdir(exist_ok=False)
    return experiment_dir


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_manifest(splits):
    return {
        split_name: [
            {
                "dataset_id": record.dataset_id,
                "dataset_version": record.dataset_version,
                "relative_path": record.relative_path,
                "label": record.label,
                "source_group": record.source_group,
                "sha256": record.sha256,
                "split_hint": record.split_hint,
            }
            for record in split_records
        ]
        for split_name, split_records in splits.items()
    }


def _plot_confusion_matrix(path, confusion, class_names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    confusion = np.asarray(confusion, dtype=np.int64)
    figure_width = min(22, max(8, len(class_names) * 0.7))
    figure, axis = plt.subplots(figsize=(figure_width, figure_width * 0.82))
    image = axis.imshow(confusion, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Held-out test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=70, ha="right", rotation_mode="anchor")
    threshold = max(confusion.max(), 1) / 2.0
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            axis.text(
                column,
                row,
                str(int(confusion[row, column])),
                ha="center",
                va="center",
                color="white" if confusion[row, column] > threshold else "black",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_training_curves(path, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [entry["epoch"] for entry in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="Train loss")
    axes[0].plot(
        epochs,
        [entry["validation"]["loss"] for entry in history],
        label="Validation loss",
    )
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    axes[0].legend()
    axes[1].plot(
        epochs,
        [entry["validation"]["f1_macro"] for entry in history],
        label="Validation macro F1",
    )
    axes[1].set(xlabel="Epoch", ylabel="Macro F1", title="Validation metric")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _small_test_set_warning(test_metrics, minimum_per_class=5, minimum_total=20):
    supports = test_metrics["support_per_class"]
    total = sum(supports)
    if total < minimum_total or any(support < minimum_per_class for support in supports):
        return (
            "Held-out test set is small ({} videos; per-class support {}). "
            "Metrics are unstable and should not be treated as a reliable estimate."
        ).format(total, supports)
    return None


def _runtime_provenance():
    try:
        import torchvision

        torchvision_version = torchvision.__version__
    except ImportError:
        torchvision_version = "unavailable"
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision_version,
        "opencv": cv2.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_names": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
    }


def train_event_classifier(
    dataset_ids,
    cache_root=None,
    checkpoint_path=None,
    init_weights_path=None,
    batch_size=None,
    epochs=None,
    seed=42,
    max_videos_per_dataset=0,
    max_videos_per_category=0,
    *,
    experiment_root=None,
    experiment_name=None,
    learning_rate=None,
    clip_frames=None,
    resolution=None,
    unfreeze_layers=None,
    device_name=None,
    mixed_precision=None,
    early_stopping_patience=None,
    scheduler_patience=None,
    license_acknowledgements=None,
    prepare_only=False,
):
    batch_size = (
        Config.EVENT_CLASSIFIER_BATCH_SIZE if batch_size is None else batch_size
    )
    epochs = Config.EVENT_CLASSIFIER_EPOCHS if epochs is None else epochs
    learning_rate = (
        Config.EVENT_CLASSIFIER_LEARNING_RATE
        if learning_rate is None
        else learning_rate
    )
    clip_frames = (
        Config.EVENT_CLASSIFIER_CLIP_FRAMES if clip_frames is None else clip_frames
    )
    resolution = (
        Config.EVENT_CLASSIFIER_RESOLUTION if resolution is None else resolution
    )
    unfreeze_layers = (
        Config.EVENT_CLASSIFIER_UNFREEZE_LAYERS
        if unfreeze_layers is None
        else unfreeze_layers
    )
    device_name = device_name or Config.EVENT_CLASSIFIER_DEVICE
    mixed_precision = mixed_precision or Config.EVENT_CLASSIFIER_MIXED_PRECISION
    early_stopping_patience = (
        Config.EVENT_CLASSIFIER_EARLY_STOPPING_PATIENCE
        if early_stopping_patience is None
        else early_stopping_patience
    )
    scheduler_patience = (
        Config.EVENT_CLASSIFIER_SCHEDULER_PATIENCE
        if scheduler_patience is None
        else scheduler_patience
    )
    init_weights_path = (
        init_weights_path or Config.EVENT_CLASSIFIER_INIT_WEIGHTS_PATH
    )
    experiment_root = (
        experiment_root or Config.EVENT_CLASSIFIER_EXPERIMENTS_DIR
    )
    if checkpoint_path is not None:
        raise ValueError(
            "Training checkpoints are written inside unique experiment directories; "
            "use --experiment-name and --experiment-root instead of --checkpoint."
        )

    integer_options = {
        "batch_size": batch_size,
        "epochs": epochs,
        "clip_frames": clip_frames,
        "resolution": resolution,
    }
    for option_name, value in integer_options.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("{} must be a positive integer".format(option_name))
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be a positive finite number")
    if not 1 <= clip_frames <= 128:
        raise ValueError("Clip frame count must be between 1 and 128")
    if not 32 <= resolution <= 512:
        raise ValueError("Resolution must be between 32 and 512 pixels")
    for limit_name, limit_value in (
        ("max_videos_per_dataset", max_videos_per_dataset),
        ("max_videos_per_category", max_videos_per_category),
    ):
        if (
            isinstance(limit_value, bool)
            or not isinstance(limit_value, int)
            or limit_value < 0
        ):
            raise ValueError("{} must be a non-negative integer".format(limit_name))
    if (
        isinstance(early_stopping_patience, bool)
        or not isinstance(early_stopping_patience, int)
        or early_stopping_patience < 1
    ):
        raise ValueError("Early-stopping patience must be a positive integer")
    if (
        isinstance(scheduler_patience, bool)
        or not isinstance(scheduler_patience, int)
        or scheduler_patience < 0
    ):
        raise ValueError("Scheduler patience must be a non-negative integer")
    if not dataset_ids or len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError("Select one or more unique datasets explicitly")
    for dataset_id in dataset_ids:
        if dataset_id not in DATASETS:
            raise ValueError("Unknown event-classifier dataset: {}".format(dataset_id))

    cache_root = get_cache_root(cache_root)
    experiment_dir = _create_experiment_directory(
        experiment_root,
        experiment_name,
        dataset_ids,
    )
    checkpoint_path = _validate_checkpoint_destination(
        experiment_dir / "best_checkpoint.pt",
        init_weights_path,
    )
    if checkpoint_path.exists():
        raise FileExistsError("Refusing to overwrite an existing experiment checkpoint")

    records, dataset_report = prepare_cached_videos(
        dataset_ids,
        cache_root=cache_root,
        clip_frames=clip_frames,
        max_videos_per_dataset=max_videos_per_dataset,
        max_videos_per_category=max_videos_per_category,
    )
    dataset_report_path = experiment_dir / "dataset_report.json"
    _write_json(dataset_report_path, dataset_report)

    configuration = {
        "status": "preflight",
        "model_version": MODEL_VERSION,
        "architecture": "MC3-18",
        "datasets": sorted(dataset_ids),
        "dataset_versions": {
            dataset_id: dataset_report["datasets"][dataset_id]["version"]
            for dataset_id in sorted(dataset_report["datasets"])
            if dataset_report["datasets"][dataset_id]["version"] is not None
        },
        "cache_root": str(cache_root),
        "experiment_directory": str(experiment_dir),
        "dataset_report": str(dataset_report_path),
        "seed": seed,
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "learning_rate": float(learning_rate),
        "clip_frames": clip_frames,
        "resolution": resolution,
        "unfreeze_layers": unfreeze_layers,
        "max_videos_per_dataset": max_videos_per_dataset,
        "max_videos_per_category": max_videos_per_category,
        "init_weights_path": str(Path(init_weights_path).expanduser().resolve()),
        "license_acknowledgements": license_acknowledgements or {},
        "runtime": _runtime_provenance(),
    }
    configuration_path = experiment_dir / "experiment_config.json"
    _write_json(configuration_path, configuration)

    if not dataset_report["is_valid"]:
        configuration["status"] = "preflight_failed"
        _write_json(configuration_path, configuration, overwrite=True)
        if prepare_only:
            return {
                "status": "preparation_report_written",
                "experiment_directory": str(experiment_dir),
                "dataset_report": str(dataset_report_path),
                "errors": dataset_report["errors"],
            }
        raise ValueError(
            "Dataset validation failed; inspect {}".format(dataset_report_path)
        )

    try:
        splits = split_video_records(records, seed=seed)
    except ValueError as error:
        dataset_report["split_error"] = str(error)
        dataset_report["split_valid"] = False
        _write_json(dataset_report_path, dataset_report, overwrite=True)
        configuration["status"] = "split_validation_failed"
        _write_json(configuration_path, configuration, overwrite=True)
        if prepare_only:
            return {
                "status": "preparation_report_written",
                "experiment_directory": str(experiment_dir),
                "dataset_report": str(dataset_report_path),
                "split_error": str(error),
            }
        raise ValueError(
            "Grouped split validation failed; inspect {}".format(dataset_report_path)
        ) from error

    dataset_report["split_valid"] = True
    split_counts = {
        split_name: dict(
            sorted(
                Counter(record.label for record in split_records).items()
            )
        )
        for split_name, split_records in splits.items()
    }
    dataset_report["split_counts"] = split_counts
    _write_json(dataset_report_path, dataset_report, overwrite=True)
    configuration["split_counts"] = split_counts

    if prepare_only:
        configuration["status"] = "prepared_only"
        _write_json(configuration_path, configuration, overwrite=True)
        return {
            "status": "prepared_only",
            "experiment_directory": str(experiment_dir),
            "dataset_report": str(dataset_report_path),
            "split_counts": split_counts,
        }

    try:
        license_report = _license_acknowledgement_report(
            dataset_ids,
            license_acknowledgements,
        )
    except PermissionError as error:
        configuration["status"] = "license_acknowledgement_required"
        configuration["license_error"] = str(error)
        _write_json(configuration_path, configuration, overwrite=True)
        raise
    configuration["license_review"] = license_report

    if not Path(init_weights_path).expanduser().is_file():
        configuration["status"] = "pretrained_checkpoint_missing"
        _write_json(configuration_path, configuration, overwrite=True)
        raise FileNotFoundError(
            "Kinetics-400 MC3-18 initialization checkpoint was not found: {}".format(
                init_weights_path
            )
        )
    configuration["init_weights_sha256"] = _sha256_file(init_weights_path)

    device = _resolve_device(device_name)
    amp_enabled = _resolve_amp_policy(mixed_precision, device)
    _seed_everything(seed)

    labels = sorted({record.label for record in records})
    if len(labels) < 2:
        configuration["status"] = "insufficient_classes"
        _write_json(configuration_path, configuration, overwrite=True)
        raise ValueError("At least two distinct event labels are required")
    label_to_index = {label: index for index, label in enumerate(labels)}
    transform = get_mc3_transform(resolution=resolution)
    datasets = {
        name: CachedVideoDataset(
            split_records,
            label_to_index,
            transform,
            clip_frames=clip_frames,
            augment=name == "train",
        )
        for name, split_records in splits.items()
    }
    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=name == "train",
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=generator if name == "train" else None,
        )
        for name, dataset in datasets.items()
    }

    model = build_mc3_model(len(labels))
    _load_backbone_weights(model, init_weights_path)
    trainable_layers = _configure_trainable_layers(model, unfreeze_layers)
    model.to(device)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("No MC3-18 parameters are configured for training")
    train_class_counts = np.bincount(
        [label_to_index[record.label] for record in splits["train"]],
        minlength=len(labels),
    )
    class_weights = _calculate_class_weights(train_class_counts)
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(learning_rate),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=scheduler_patience,
    )
    scaler = _make_grad_scaler(amp_enabled)

    configuration.update(
        {
            "status": "training",
            "device": str(device),
            "mixed_precision": amp_enabled,
            "label_to_index": label_to_index,
            "label_to_index_order": labels,
            "trainable_layers": trainable_layers,
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in trainable_parameters
            ),
            "total_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "class_weights": class_weights.tolist(),
            "license_review": license_report,
        }
    )
    _write_json(configuration_path, configuration, overwrite=True)
    _write_json(experiment_dir / "split_manifest.json", _split_manifest(splits))

    history = []
    best_validation_f1 = -1.0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    best_validation_metrics = None
    actual_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        _keep_frozen_batch_norms_in_eval(model, trainable_layers)
        running_loss = 0.0
        seen = 0
        for batch_index, (videos, targets) in enumerate(loaders["train"], start=1):
            videos = videos.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else contextlib.nullcontext()
            )
            try:
                with autocast:
                    logits = model(videos)
                    loss = loss_function(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            except RuntimeError as error:
                if device.type == "cuda" and "out of memory" in str(error).lower():
                    torch.cuda.empty_cache()
                    raise RuntimeError(
                        "CUDA ran out of memory. Retry with --batch-size 1, a smaller "
                        "--resolution/--clip-frames value, or --device cpu."
                    ) from error
                raise
            running_loss += float(loss.detach().item()) * targets.shape[0]
            seen += targets.shape[0]
            print(
                "epoch {}/{} batch {}/{} loss={:.4f}".format(
                    epoch,
                    epochs,
                    batch_index,
                    len(loaders["train"]),
                    running_loss / max(seen, 1),
                ),
                flush=True,
            )

        validation_metrics = _evaluate(
            model,
            loaders["validation"],
            loss_function,
            device,
            labels,
            amp_enabled=amp_enabled,
        )
        scheduler.step(validation_metrics["loss"])
        current_learning_rate = float(optimizer.param_groups[0]["lr"])
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "validation": validation_metrics,
            "learning_rate": current_learning_rate,
        }
        history.append(epoch_metrics)
        actual_epochs = epoch
        print(json.dumps(epoch_metrics, sort_keys=True), flush=True)

        validation_f1 = validation_metrics["f1_macro"]
        improved = validation_f1 > best_validation_f1 + 1e-8
        tied_but_lower_loss = (
            abs(validation_f1 - best_validation_f1) <= 1e-8
            and validation_metrics["loss"] < best_validation_loss
        )
        if improved or tied_but_lower_loss:
            best_validation_f1 = validation_f1
            best_validation_loss = validation_metrics["loss"]
            best_validation_metrics = validation_metrics
            epochs_without_improvement = 0
            checkpoint_payload = {
                "schema_version": 1,
                "model_version": MODEL_VERSION,
                "architecture": "MC3-18",
                "model_state_dict": model.state_dict(),
                "label_to_index": label_to_index,
                "dataset_versions": {
                    dataset_id: dataset_report["datasets"][dataset_id]["version"]
                    for dataset_id in sorted(dataset_ids)
                },
                "training_config": {
                    "datasets": sorted(dataset_ids),
                    "seed": seed,
                    "batch_size": batch_size,
                    "epochs": actual_epochs,
                    "learning_rate": float(learning_rate),
                    "num_clip_frames": clip_frames,
                    "resolution": resolution,
                    "unfreeze_layers": trainable_layers,
                    "init_weights_path": str(Path(init_weights_path).resolve()),
                    "init_weights_sha256": configuration["init_weights_sha256"],
                    "class_weights": class_weights.tolist(),
                },
                "validation_metrics": validation_metrics,
            }
            _write_checkpoint(checkpoint_path, checkpoint_payload, overwrite=True)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stopping_patience:
            print(
                "Early stopping after {} epochs without validation macro-F1 improvement.".format(
                    epochs_without_improvement
                ),
                flush=True,
            )
            break

    if best_validation_metrics is None or not checkpoint_path.is_file():
        raise RuntimeError("Training completed without saving a best validation checkpoint")
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = _evaluate(
        model,
        loaders["test"],
        loss_function,
        device,
        labels,
        amp_enabled=amp_enabled,
    )
    majority_baseline = _majority_class_baseline(
        [label_to_index[record.label] for record in splits["train"]],
        [label_to_index[record.label] for record in splits["test"]],
        len(labels),
        labels,
    )
    small_test_warning = _small_test_set_warning(test_metrics)

    configuration.update(
        {
            "status": "completed",
            "epochs_completed": actual_epochs,
            "best_validation_macro_f1": best_validation_f1,
            "best_validation_loss": best_validation_loss,
            "checkpoint_path": str(checkpoint_path),
            "test_set_warning": small_test_warning,
        }
    )
    metrics = {
        "test": test_metrics,
        "majority_class_baseline": majority_baseline,
        "best_validation": best_validation_metrics,
        "test_set_warning": small_test_warning,
        "test_set_is_small": small_test_warning is not None,
    }
    _write_json(experiment_dir / "training_history.json", history)
    _write_json(experiment_dir / "classification_report.json", test_metrics["classification_report"])
    _write_json(experiment_dir / "metrics.json", metrics)
    _plot_confusion_matrix(
        experiment_dir / "confusion_matrix.png",
        np.asarray(test_metrics["confusion_matrix"], dtype=np.int64),
        labels,
    )
    _plot_training_curves(experiment_dir / "training_curves.png", history)
    _write_json(configuration_path, configuration, overwrite=True)
    if small_test_warning:
        print("WARNING: {}".format(small_test_warning), flush=True)
    print(json.dumps({"test": test_metrics, "majority_class_baseline": majority_baseline}, sort_keys=True))
    return {
        "status": "completed",
        "experiment_directory": str(experiment_dir),
        "checkpoint_path": str(checkpoint_path),
        "configuration": configuration,
        "history": history,
        "metrics": metrics,
    }


def _environment_datasets():
    return [
        item.strip()
        for item in os.environ.get("EVENT_CLASSIFIER_DATASETS", "").split(",")
        if item.strip()
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Validate explicitly cached video samples, then train a separate MC3-18 "
            "event classifier. This command never downloads datasets."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASETS),
        default=_environment_datasets() or None,
        help="Explicit dataset selection; defaults to EVENT_CLASSIFIER_DATASETS.",
    )
    parser.add_argument("--cache-dir", default=os.environ.get("ANOMOLOY_DATA_CACHE"))
    parser.add_argument(
        "--experiment-root",
        default=Config.EVENT_CLASSIFIER_EXPERIMENTS_DIR,
    )
    parser.add_argument("--experiment-name")
    parser.add_argument(
        "--init-weights",
        default=os.environ.get(
            "EVENT_CLASSIFIER_INIT_WEIGHTS_PATH",
            Config.EVENT_CLASSIFIER_INIT_WEIGHTS_PATH,
        ),
    )
    parser.add_argument(
        "--max-videos-per-dataset",
        type=int,
        default=int(os.environ.get("EVENT_CLASSIFIER_MAX_VIDEOS_PER_DATASET", "0")),
    )
    parser.add_argument(
        "--max-videos-per-category",
        type=int,
        default=int(os.environ.get("EVENT_CLASSIFIER_MAX_VIDEOS_PER_CATEGORY", "0")),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=Config.EVENT_CLASSIFIER_BATCH_SIZE,
    )
    parser.add_argument("--epochs", type=int, default=Config.EVENT_CLASSIFIER_EPOCHS)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=Config.EVENT_CLASSIFIER_LEARNING_RATE,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--clip-frames",
        type=int,
        default=Config.EVENT_CLASSIFIER_CLIP_FRAMES,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=Config.EVENT_CLASSIFIER_RESOLUTION,
    )
    parser.add_argument(
        "--unfreeze-layers",
        default=Config.EVENT_CLASSIFIER_UNFREEZE_LAYERS,
        help="Comma-separated MC3 layers to fine-tune, or 'all'; fc is always trainable.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=Config.EVENT_CLASSIFIER_DEVICE,
    )
    parser.add_argument(
        "--mixed-precision",
        choices=("auto", "on", "off"),
        default=Config.EVENT_CLASSIFIER_MIXED_PRECISION,
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=Config.EVENT_CLASSIFIER_EARLY_STOPPING_PATIENCE,
    )
    parser.add_argument(
        "--scheduler-patience",
        type=int,
        default=Config.EVENT_CLASSIFIER_SCHEDULER_PATIENCE,
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate samples and splits and save a report without starting model training.",
    )
    parser.add_argument(
        "--confirm-noncommercial-use",
        action="store_true",
        help="Acknowledge Ano-AAD CC BY-NC-SA 4.0 terms and noncommercial use.",
    )
    parser.add_argument(
        "--confirm-atm-license-review",
        action="store_true",
        help="Acknowledge that ATM's metadata and dataset card report different licenses.",
    )
    parser.add_argument(
        "--confirm-xd-license-review",
        action="store_true",
        help="Acknowledge review of XD-Violence's Unknown license status.",
    )
    args = parser.parse_args(argv)
    if not args.datasets:
        parser.error("Select one or more datasets explicitly; no dataset is selected by default")
    acknowledgements = {
        "confirm_noncommercial_use": args.confirm_noncommercial_use,
        "confirm_atm_license_review": args.confirm_atm_license_review,
        "confirm_xd_license_review": args.confirm_xd_license_review,
    }
    try:
        result = train_event_classifier(
            args.datasets,
            cache_root=args.cache_dir,
            init_weights_path=args.init_weights,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            max_videos_per_dataset=args.max_videos_per_dataset,
            max_videos_per_category=args.max_videos_per_category,
            experiment_root=args.experiment_root,
            experiment_name=args.experiment_name,
            learning_rate=args.learning_rate,
            clip_frames=args.clip_frames,
            resolution=args.resolution,
            unfreeze_layers=args.unfreeze_layers,
            device_name=args.device,
            mixed_precision=args.mixed_precision,
            early_stopping_patience=args.early_stopping_patience,
            scheduler_patience=args.scheduler_patience,
            license_acknowledgements=acknowledgements,
            prepare_only=args.prepare_only,
        )
    except (FileNotFoundError, PermissionError, RuntimeError, ValueError) as error:
        parser.exit(2, "error: {}\n".format(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
