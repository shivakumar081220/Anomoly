import logging
import os
import pickle
import tempfile
from functools import lru_cache

import cv2
import numpy as np
import torch

from backend.inference import (
    ffmpeg_encode_video,
    generate_video_frames,
    validate_video,
)
from utils.utils import get_torch_device


logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load_detector(weights_path, device_name, confidence_threshold, iou_threshold):
    if not weights_path or not os.path.isfile(weights_path):
        raise FileNotFoundError("Object detection weights are unavailable")

    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    categories = tuple(weights.meta["categories"])
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=len(categories),
        score_thresh=confidence_threshold,
        nms_thresh=iou_threshold,
        progress=False,
    )
    state_dict = _load_state_dict(weights_path)
    model.load_state_dict(state_dict)

    device = torch.device(device_name)
    try:
        model = model.to(device)
    except RuntimeError:
        if device.type != "cuda":
            raise
        logger.warning("Object detector could not use CUDA; falling back to CPU")
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        model = model.to(device)
    model.eval()
    return model, categories, str(device)


def _load_state_dict(weights_path):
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
        raise ValueError("Object detection checkpoint is invalid") from error
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise ValueError("Object detection weights must contain a state dictionary")
    return checkpoint


def _detector_for_config(config):
    confidence = float(config.get("OBJECT_DETECTION_CONFIDENCE_THRESHOLD", 0.5))
    iou = float(config.get("OBJECT_DETECTION_IOU_THRESHOLD", 0.5))
    if not 0 <= confidence <= 1 or not 0 <= iou <= 1:
        raise ValueError("Object detection thresholds must be between zero and one")
    weights_path = str(config.get("OBJECT_DETECTION_WEIGHTS_PATH") or "")
    device = str(get_torch_device())
    return _load_detector(weights_path, device, confidence, iou)


def select_anomaly_frame_indices(
    scores,
    threshold,
    is_anomaly,
    frame_count,
    fps,
    sample_fps=1.0,
    all_frames=False,
):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")
    if frame_count <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video frame count and FPS must be positive")
    if not np.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Object detection sampling FPS must be positive")
    if all_frames:
        return list(range(frame_count))
    if not is_anomaly:
        return []

    frame_step = max(1, int(round(fps / sample_fps)))
    selected = set()
    for segment_index, score in enumerate(values):
        if score < threshold:
            continue
        start = min(
            frame_count - 1,
            int(segment_index * frame_count / values.size),
        )
        end = int((segment_index + 1) * frame_count / values.size)
        end = min(frame_count, max(start + 1, end))
        selected.update(range(start, end, frame_step))
    return sorted(selected)


def _frame_is_anomaly(frame_index, frame_count, scores, threshold, is_anomaly):
    if not is_anomaly:
        return False
    score_index = min(frame_index * len(scores) // frame_count, len(scores) - 1)
    return bool(scores[score_index] >= threshold)


def _detect_frames(frames, model, categories, device, confidence_threshold):
    images = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(np.ascontiguousarray(rgb))
        images.append(image.permute(2, 0, 1).to(dtype=torch.float32).div_(255.0))
    with torch.no_grad():
        predictions = model([image.to(device) for image in images])
    if len(predictions) != len(frames):
        raise ValueError("Object detector returned an unexpected batch size")

    results = []
    for frame, prediction in zip(frames, predictions):
        height, width = frame.shape[:2]
        detections = []
        for box, label, confidence in zip(
            prediction["boxes"].detach().cpu().tolist(),
            prediction["labels"].detach().cpu().tolist(),
            prediction["scores"].detach().cpu().tolist(),
        ):
            if not np.isfinite(confidence) or confidence < confidence_threshold:
                continue
            if label < 0 or label >= len(categories):
                raise ValueError("Object detector returned an unknown category index")
            x1, y1, x2, y2 = box
            bbox = {
                "x1": max(0, min(width - 1, int(round(x1)))),
                "y1": max(0, min(height - 1, int(round(y1)))),
                "x2": max(0, min(width - 1, int(round(x2)))),
                "y2": max(0, min(height - 1, int(round(y2)))),
            }
            if bbox["x2"] <= bbox["x1"] or bbox["y2"] <= bbox["y1"]:
                continue
            detections.append(
                {
                    "class_name": categories[label],
                    "confidence": round(float(confidence), 4),
                    "bbox": bbox,
                }
            )
        results.append(detections)
    if len(results) != len(frames):
        raise ValueError("Object detector returned an unexpected batch size")
    return results


def _append_detection_results(
    results,
    frame_batch,
    scores,
    threshold,
    is_anomaly,
    metadata,
    model,
    categories,
    device,
    confidence_threshold,
):
    detections = _detect_frames(
        [frame for _, frame in frame_batch],
        model,
        categories,
        device,
        confidence_threshold,
    )
    for (frame_index, _), objects in zip(frame_batch, detections):
        frame_count = metadata["frame_count"]
        score_index = min(frame_index * len(scores) // frame_count, len(scores) - 1)
        results.append(
            {
                "frame_index": frame_index,
                "timestamp": round(frame_index / metadata["fps"], 3),
                "anomaly_score": float(scores[score_index]),
                "anomaly_associated": _frame_is_anomaly(
                    frame_index,
                    frame_count,
                    scores,
                    threshold,
                    is_anomaly,
                ),
                "objects": objects,
            }
        )


def detect_anomaly_frames(
    video_path,
    scores,
    threshold,
    is_anomaly,
    all_frames=False,
    config=None,
):
    config = config or {}
    try:
        metadata = validate_video(video_path)
        values = np.asarray(scores, dtype=np.float64).reshape(-1)
        frame_indices = select_anomaly_frame_indices(
            values,
            threshold,
            is_anomaly,
            metadata["frame_count"],
            metadata["fps"],
            sample_fps=float(config.get("OBJECT_DETECTION_SAMPLE_FPS", 1.0)),
            all_frames=all_frames,
        )
        if not frame_indices:
            return {
                "status": "completed",
                "detections": [],
                "frames_processed": 0,
                "all_frames": bool(all_frames),
                "message": "No anomaly-associated frames were selected.",
            }

        model, categories, device = _detector_for_config(config)
        confidence_threshold = float(
            config.get("OBJECT_DETECTION_CONFIDENCE_THRESHOLD", 0.5)
        )
        batch_size = int(config.get("OBJECT_DETECTION_BATCH_SIZE", 2))
        if batch_size <= 0:
            raise ValueError("Object detection batch size must be positive")
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            capture.release()
            raise ValueError("OpenCV could not decode the video for object detection")

        results = []
        frame_batch = []
        selected = iter(frame_indices)
        next_selected = next(selected, None)
        frame_index = 0
        try:
            while next_selected is not None:
                has_frame, frame = capture.read()
                if not has_frame:
                    break
                if frame_index == next_selected:
                    frame_batch.append((frame_index, frame.copy()))
                    if len(frame_batch) >= batch_size:
                        _append_detection_results(
                            results,
                            frame_batch,
                            values,
                            threshold,
                            is_anomaly,
                            metadata,
                            model,
                            categories,
                            device,
                            confidence_threshold,
                        )
                        frame_batch.clear()
                    next_selected = next(selected, None)
                frame_index += 1
            if frame_batch:
                _append_detection_results(
                    results,
                    frame_batch,
                    values,
                    threshold,
                    is_anomaly,
                    metadata,
                    model,
                    categories,
                    device,
                    confidence_threshold,
                )
        finally:
            capture.release()

        return {
            "status": "completed",
            "detections": results,
            "frames_processed": len(results),
            "all_frames": bool(all_frames),
            "sampling_fps": float(config.get("OBJECT_DETECTION_SAMPLE_FPS", 1.0)),
            "batch_size": batch_size,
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
        logger.exception("Optional object detection is unavailable for %s", video_path)
        return {
            "status": "unavailable",
            "detections": [],
            "frames_processed": 0,
            "all_frames": bool(all_frames),
            "message": (
                "Object detection could not run. Check the optional model weights "
                "and server log."
            ),
        }


def annotate_video(
    input_video,
    output_video,
    scores,
    threshold,
    is_anomaly,
    detection_result,
    config,
):
    boxes = [
        item
        for item in detection_result.get("detections", [])
        if item.get("anomaly_associated") and item.get("objects")
    ]
    if not boxes:
        return output_video

    temp_dir = config["TEMP_DIR"]
    os.makedirs(temp_dir, exist_ok=True)
    frame_video = _temporary_mp4(temp_dir, "object-frames-")
    encoded_video = _temporary_mp4(temp_dir, "object-encoded-")
    try:
        generate_video_frames(
            input_video,
            frame_video,
            scores,
            threshold,
            is_anomaly,
            object_detections=boxes,
        )
        ffmpeg_encode_video(
            frame_video,
            encoded_video,
            with_alarm=is_anomaly,
            original_video=input_video,
        )
        if not os.path.isfile(encoded_video) or os.path.getsize(encoded_video) == 0:
            raise RuntimeError("Object-annotated video encoding produced no output")
        os.replace(encoded_video, output_video)
    finally:
        for path in (frame_video, encoded_video):
            if os.path.isfile(path):
                os.remove(path)
    return output_video


def _temporary_mp4(directory, prefix):
    descriptor, path = tempfile.mkstemp(suffix=".mp4", prefix=prefix, dir=directory)
    os.close(descriptor)
    return path
