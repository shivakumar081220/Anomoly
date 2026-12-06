"""Optional MC3-18 event classification for anomaly-associated video segments."""

import logging
import os
import pickle
from functools import lru_cache

import cv2
import numpy as np
import torch

from backend.core.event_classifier_model import build_mc3_model, get_mc3_transform
from backend.inference import validate_video
from training.dataset_access import DATASETS
from utils.utils import get_torch_device


logger = logging.getLogger(__name__)
NUM_CLIP_FRAMES = 16


def _unclassified(reason, confidence=None, model_version=None, dataset_versions=None):
    return {
        "status": "unclassified",
        "event_category": None,
        "confidence": confidence,
        "reason": reason,
        "model_version": model_version,
        "dataset_versions": dataset_versions or {},
        "confidence_is_calibrated": False,
    }


@lru_cache(maxsize=2)
def _load_classifier(weights_path, device_name, modified_ns):
    del modified_ns
    if not weights_path or not os.path.isfile(weights_path):
        raise FileNotFoundError("Event-classification checkpoint is unavailable")

    try:
        try:
            checkpoint = torch.load(
                weights_path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(weights_path, map_location="cpu")
    except (EOFError, pickle.UnpicklingError) as error:
        raise ValueError("Event-classification checkpoint is invalid") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
        raise ValueError("Event-classification checkpoint metadata is invalid")

    label_to_index = checkpoint.get("label_to_index")
    if not isinstance(label_to_index, dict) or len(label_to_index) < 2:
        raise ValueError("Event-classification checkpoint has no valid label mapping")
    if any(
        not isinstance(label, str)
        or isinstance(index, bool)
        or not isinstance(index, int)
        for label, index in label_to_index.items()
    ):
        raise ValueError("Event-classification label mapping is invalid")
    if any(
        label.partition("::")[0] not in DATASETS
        or not label.partition("::")[2].strip()
        for label in label_to_index
    ):
        raise ValueError("Event-classification checkpoint contains an unsupported class")
    if set(label_to_index.values()) != set(range(len(label_to_index))):
        raise ValueError("Event-classification label indexes are not contiguous")

    model = build_mc3_model(len(label_to_index))
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Event-classification checkpoint has no model state")
    model.load_state_dict(state_dict)

    labels = tuple(
        label
        for label, _index in sorted(label_to_index.items(), key=lambda item: item[1])
    )
    dataset_versions = checkpoint.get("dataset_versions")
    if not isinstance(dataset_versions, dict):
        raise ValueError("Event-classification dataset version metadata is invalid")
    training_config = checkpoint.get("training_config", {})
    if not isinstance(training_config, dict):
        raise ValueError("Event-classification preprocessing metadata is invalid")
    clip_frames = training_config.get("num_clip_frames", NUM_CLIP_FRAMES)
    resolution = training_config.get("resolution", 112)
    if (
        isinstance(clip_frames, bool)
        or not isinstance(clip_frames, int)
        or not 1 <= clip_frames <= 128
    ):
        raise ValueError("Event-classification clip length is invalid")
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, int)
        or not 32 <= resolution <= 512
    ):
        raise ValueError("Event-classification resolution is invalid")

    device = torch.device(device_name)
    try:
        model = model.to(device)
    except RuntimeError:
        if device.type != "cuda":
            raise
        logger.warning("Event classifier could not use CUDA; falling back to CPU")
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        model = model.to(device)
    model.eval()
    return (
        model,
        labels,
        get_mc3_transform(resolution=resolution),
        str(device),
        checkpoint["model_version"],
        dataset_versions,
        {"clip_frames": clip_frames, "resolution": resolution},
    )


def _highest_anomaly_segment(scores, threshold, is_anomaly):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")
    if not np.isfinite(threshold):
        raise ValueError("Anomaly threshold must be finite")
    if not is_anomaly:
        return values, None
    candidates = np.flatnonzero(values >= threshold)
    if not candidates.size:
        return values, None
    return values, int(candidates[np.argmax(values[candidates])])


def _read_anomaly_clip(
    video_path,
    segment_index,
    segment_count,
    frame_count,
    num_frames=NUM_CLIP_FRAMES,
):
    start = min(
        frame_count - 1,
        int(segment_index * frame_count / segment_count),
    )
    end = min(
        frame_count,
        max(start + 1, int((segment_index + 1) * frame_count / segment_count)),
    )
    frame_indices = np.linspace(
        start,
        end - 1,
        num_frames,
    ).round().astype(int)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not decode the video for event classification")
    frames = []
    try:
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            has_frame, frame = capture.read()
            if not has_frame:
                raise ValueError("Could not read the selected anomaly clip")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(frames, axis=0)


def classify_event(video_path, scores, threshold, is_anomaly, config=None):
    config = config or {}
    try:
        values, segment_index = _highest_anomaly_segment(scores, threshold, is_anomaly)
        if segment_index is None:
            return _unclassified("No anomaly-associated segment was available to classify.")

        weights_path = str(config.get("EVENT_CLASSIFIER_CHECKPOINT_PATH") or "")
        if not weights_path or not os.path.isfile(weights_path):
            return _unclassified("Event-classification weights are not configured.")

        confidence_threshold = float(
            config.get("EVENT_CLASSIFIER_MIN_CONFIDENCE", 0.65)
        )
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("Event-classification threshold must be between zero and one")

        metadata = validate_video(video_path)
        modified_ns = os.stat(weights_path).st_mtime_ns
        classifier = _load_classifier(
            weights_path,
            str(get_torch_device()),
            modified_ns,
        )
        if len(classifier) == 6:
            (
                model,
                labels,
                transforms,
                device,
                model_version,
                dataset_versions,
            ) = classifier
            preprocessing = {"clip_frames": NUM_CLIP_FRAMES}
        else:
            (
                model,
                labels,
                transforms,
                device,
                model_version,
                dataset_versions,
                preprocessing,
            ) = classifier
        clip = _read_anomaly_clip(
            video_path,
            segment_index,
            len(values),
            metadata["frame_count"],
            num_frames=preprocessing["clip_frames"],
        )
        clip_tensor = torch.from_numpy(clip).permute(0, 3, 1, 2).contiguous()
        video_tensor = transforms(clip_tensor).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(video_tensor)
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != len(labels):
            raise ValueError("Event classifier returned an invalid output shape")
        probabilities = torch.softmax(logits[0], dim=0)
        if not torch.isfinite(probabilities).all():
            raise ValueError("Event classifier returned non-finite scores")

        confidence, class_index = probabilities.max(dim=0)
        confidence_value = float(confidence.detach().cpu().item())
        if confidence_value < confidence_threshold:
            return _unclassified(
                "The highest event score was below the configured confidence threshold.",
                confidence=round(confidence_value, 6),
                model_version=model_version,
                dataset_versions=dataset_versions,
            )

        start_frame = min(
            metadata["frame_count"] - 1,
            int(segment_index * metadata["frame_count"] / len(values)),
        )
        return {
            "status": "classified",
            "event_category": labels[int(class_index.detach().cpu().item())],
            "confidence": round(confidence_value, 6),
            "reason": None,
            "model_version": model_version,
            "dataset_versions": dataset_versions,
            "segment_index": segment_index,
            "timestamp": round(start_frame / metadata["fps"], 3),
            "confidence_is_calibrated": False,
        }
    except (
        AttributeError,
        FileNotFoundError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        cv2.error,
    ):
        logger.exception("Optional event classification is unavailable for %s", video_path)
        return _unclassified(
            "Event classification could not run. Check the optional checkpoint and server log."
        )
