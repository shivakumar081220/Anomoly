import logging
import os
import pickle
from functools import lru_cache

import cv2
import numpy as np
import torch

from backend.inference import validate_video
from utils.utils import get_torch_device


logger = logging.getLogger(__name__)
MODEL_NAME = "MC3-18 / Kinetics-400"
CLIP_FRAMES = 16


@lru_cache(maxsize=2)
def _load_classifier(weights_path, device_name):
    if not weights_path or not os.path.isfile(weights_path):
        raise FileNotFoundError("Activity-classification weights are unavailable")

    from torchvision.models.video import MC3_18_Weights, mc3_18

    weights = MC3_18_Weights.KINETICS400_V1
    categories = tuple(weights.meta["categories"])
    model = mc3_18(weights=None, progress=False)
    try:
        try:
            state_dict = torch.load(
                weights_path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            state_dict = torch.load(weights_path, map_location="cpu")
    except (EOFError, pickle.UnpicklingError) as error:
        raise ValueError("Activity-classification checkpoint is invalid") from error
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("Activity-classification weights must contain a state dictionary")
    model.load_state_dict(state_dict)

    device = torch.device(device_name)
    try:
        model = model.to(device)
    except RuntimeError:
        if device.type != "cuda":
            raise
        logger.warning("Activity classifier could not use CUDA; falling back to CPU")
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        model = model.to(device)
    model.eval()
    return model, categories, weights.transforms(), str(device)


def _unclassified(reason, model=None):
    return {
        "status": "unclassified",
        "activity": None,
        "confidence": None,
        "reason": reason,
        "model": model,
    }


def _highest_suspicious_segment(scores, threshold, is_anomaly):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")
    if not is_anomaly:
        return values, None
    candidates = np.flatnonzero(values >= threshold)
    if not candidates.size:
        return values, None
    return values, int(candidates[np.argmax(values[candidates])])


def _read_segment_clip(video_path, segment_index, segment_count, frame_count):
    start = min(
        frame_count - 1,
        int(segment_index * frame_count / segment_count),
    )
    end = int((segment_index + 1) * frame_count / segment_count)
    end = min(frame_count, max(start + 1, end))
    frame_indices = np.linspace(start, end - 1, CLIP_FRAMES).round().astype(int)

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not decode the video for activity classification")
    frames = []
    try:
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            has_frame, frame = capture.read()
            if not has_frame:
                raise ValueError(
                    "Could not read the selected video segment for activity classification"
                )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(frames, axis=0)


def classify_activity(
    video_path,
    scores,
    threshold,
    is_anomaly,
    config=None,
):
    config = config or {}
    try:
        values, segment_index = _highest_suspicious_segment(
            scores,
            threshold,
            is_anomaly,
        )
        if segment_index is None:
            return _unclassified("No anomaly-associated segment was available to classify.")

        weights_path = str(config.get("ACTIVITY_CLASSIFIER_WEIGHTS_PATH") or "")
        if not weights_path or not os.path.isfile(weights_path):
            return _unclassified("Activity-classification weights are not configured.")

        metadata = validate_video(video_path)
        model, categories, transforms, device = _load_classifier(
            weights_path,
            str(get_torch_device()),
        )
        clip = _read_segment_clip(
            video_path,
            segment_index,
            len(values),
            metadata["frame_count"],
        )
        clip_tensor = torch.from_numpy(clip).permute(0, 3, 1, 2).contiguous()
        video_tensor = transforms(clip_tensor).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(video_tensor)
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != len(categories):
            raise ValueError("Activity classifier returned an invalid output shape")
        probabilities = torch.softmax(logits[0], dim=0)
        if not torch.isfinite(probabilities).all():
            raise ValueError("Activity classifier returned non-finite scores")
        confidence, class_index = probabilities.max(dim=0)
        confidence_value = float(confidence.detach().cpu().item())
        minimum_confidence = float(
            config.get("ACTIVITY_CLASSIFIER_MIN_CONFIDENCE", 0.5)
        )
        if not 0 <= minimum_confidence <= 1:
            raise ValueError("Activity classification threshold must be between zero and one")
        if confidence_value < minimum_confidence:
            return _unclassified(
                "The highest supported activity score was below the configured threshold.",
                model=MODEL_NAME,
            )

        start_frame = min(
            metadata["frame_count"] - 1,
            int(segment_index * metadata["frame_count"] / len(values)),
        )
        return {
            "status": "classified",
            "activity": categories[int(class_index.detach().cpu().item())],
            "confidence": round(confidence_value, 6),
            "model": MODEL_NAME,
            "segment_index": segment_index,
            "timestamp": round(start_frame / metadata["fps"], 3),
            "confidence_is_calibrated": False,
        }
    except (
        AttributeError,
        FileNotFoundError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        cv2.error,
    ):
        logger.exception("Optional activity classification is unavailable for %s", video_path)
        return _unclassified(
            "Activity classification could not run. Check the optional model weights "
            "and server log."
        )
