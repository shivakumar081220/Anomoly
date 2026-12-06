import logging
import os

import cv2
import numpy as np
import torch

from backend import explainability
from backend.inference import (
    CLIP_LENGTH,
    N_SEGMENTS,
    extract_video_features,
    iter_video_clips,
    validate_video,
)


logger = logging.getLogger(__name__)
MAX_HEATMAPS = 8
TIMELINE_FILENAME = "frame_scores.npy"


class InvalidTimelineDataError(RuntimeError):
    """Raised when a stored frame-score timeline cannot be served safely."""


def create_explainability_artifacts(
    video_path,
    models,
    existing_scores,
    existing_threshold,
    existing_is_anomaly,
    output_dir,
):
    c3d, detector = models
    metadata = validate_video(video_path)
    smoothed_scores = np.asarray(existing_scores, dtype=np.float64).reshape(-1)
    if smoothed_scores.shape != (N_SEGMENTS,) or not np.isfinite(smoothed_scores).all():
        raise ValueError("Explainability requires the 32 finite inference segment scores")
    threshold = float(existing_threshold)
    if not np.isfinite(threshold):
        raise ValueError("Explainability requires a finite inference threshold")
    clip_features = extract_video_features(video_path, c3d)
    is_anomaly = bool(existing_is_anomaly)

    os.makedirs(output_dir, exist_ok=True)
    _write_frame_timeline(
        os.path.join(output_dir, TIMELINE_FILENAME),
        smoothed_scores,
        metadata["frame_count"],
    )

    segment_indexes = [
        index
        for index, score in enumerate(smoothed_scores)
        if is_anomaly and score >= threshold
    ]
    selected_indexes = sorted(
        sorted(segment_indexes, key=lambda index: (-smoothed_scores[index], index))[
            :MAX_HEATMAPS
        ]
    )
    gradient_details = explainability.feature_gradients_for_segments(
        clip_features,
        detector,
        selected_indexes,
    )
    selected_clips = _select_representative_clips(clip_features, gradient_details)
    heatmaps = _generate_heatmaps(
        video_path,
        c3d,
        selected_clips,
        smoothed_scores,
        threshold,
        metadata,
        output_dir,
    )

    segments = []
    crossing_count = 0
    for index, score in enumerate(smoothed_scores):
        frame_start, frame_end = explainability.segment_frame_range(
            index,
            metadata["frame_count"],
            len(smoothed_scores),
        )
        above_threshold = bool(score >= threshold)
        if above_threshold:
            crossing_count += 1
        suspicious = bool(is_anomaly and above_threshold)
        timestamp = frame_start / metadata["fps"]
        end_timestamp = frame_end / metadata["fps"]
        label = explainability.describe_segment(
            float(score),
            threshold,
            index,
            _format_time(timestamp),
        )
        if above_threshold and not is_anomaly:
            label = (
                "Segment {} scored {:.5f}, above the {:.5f} threshold, but the "
                "video-level persistence and area criteria were not met; it is "
                "not highlighted as an anomaly."
            ).format(index + 1, score, threshold)
        segments.append(
            {
                "segment_index": index,
                "start_frame": frame_start,
                "end_frame": frame_end,
                "start_seconds": round(timestamp, 3),
                "end_seconds": round(end_timestamp, 3),
                "start_label": _format_time(timestamp),
                "end_label": _format_time(end_timestamp),
                "score": float(score),
                "threshold": float(threshold),
                "above_threshold": above_threshold,
                "classified_suspicious": suspicious,
                "explanation": label,
                "heatmap": heatmaps.get(index),
            }
        )

    return {
        "enabled": True,
        "available": True,
        "method": "Grad-CAM on the C3D conv5b layer",
        "frame_count": metadata["frame_count"],
        "fps": metadata["fps"],
        "duration": metadata["duration"],
        "score_resolution": (
            "The detector emits 32 temporal segment scores. Each frame timeline "
            "value is the corresponding segment score projected onto decoded "
            "frames; frames are not independently classified."
        ),
        "attribution_target": (
            "Grad-CAM differentiates the raw sigmoid output for a selected "
            "segment; the displayed decision score is the smoothed value."
        ),
        "visual_resolution": (
            "Each overlay is calculated for a representative 16-frame C3D clip "
            "and upsampled from the conv5b feature map to the source frame size."
        ),
        "confidence": {
            "calibrated": False,
            "value": None,
            "message": (
                "The sigmoid anomaly score is not calibrated as a probability "
                "or confidence value."
            ),
        },
        "classification_basis": {
            "video_status": "abnormal" if is_anomaly else "normal",
            "max_score": float(np.max(smoothed_scores)),
            "threshold": float(threshold),
            "segments_at_or_above_threshold": crossing_count,
            "segment_count": int(len(smoothed_scores)),
            "persistence_and_area_checks_applied": True,
        },
        "heatmap_count": len(heatmaps),
        "segments": segments,
        "message": (
            "The model classified this video as abnormal after its score, "
            "persistence, and anomalous-area checks."
            if is_anomaly
            else "The model classified this video as normal; no regions are highlighted."
        ),
    }


def load_frame_timeline(output_dir, start_frame=0, limit=1000, max_points=None):
    timeline_path = os.path.join(output_dir, TIMELINE_FILENAME)
    if not os.path.isfile(timeline_path):
        raise FileNotFoundError("Explainability timeline is not available")
    try:
        frame_scores = np.load(timeline_path, mmap_mode="r", allow_pickle=False)
    except (EOFError, ValueError) as error:
        raise InvalidTimelineDataError(
            "Frame timeline data is invalid"
        ) from error
    if (
        frame_scores.ndim != 1
        or frame_scores.size == 0
        or not np.issubdtype(frame_scores.dtype, np.number)
        or np.issubdtype(frame_scores.dtype, np.complexfloating)
    ):
        raise InvalidTimelineDataError("Frame timeline data is invalid")
    frame_count = int(frame_scores.shape[0])
    if max_points is not None:
        if max_points <= 0:
            raise ValueError("max_points must be positive")
        indexes = np.linspace(
            0,
            max(frame_count - 1, 0),
            num=min(frame_count, max_points),
            dtype=np.int64,
        )
    else:
        if start_frame < 0 or start_frame >= frame_count or limit <= 0:
            raise ValueError("Timeline range is out of bounds")
        indexes = np.arange(start_frame, min(start_frame + limit, frame_count))
    scores = np.asarray(frame_scores[indexes], dtype=np.float32)
    if not np.isfinite(scores).all():
        raise InvalidTimelineDataError("Frame timeline data is invalid")
    return {
        "frame_indices": indexes.tolist(),
        "scores": scores.tolist(),
        "frame_count": frame_count,
    }


def _write_frame_timeline(path, scores, frame_count):
    if frame_count <= 0:
        raise ValueError("Video frame count must be positive")
    frame_scores = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(frame_count,),
    )
    chunk_size = 65536
    for start in range(0, frame_count, chunk_size):
        end = min(start + chunk_size, frame_count)
        frame_indexes = np.arange(start, end, dtype=np.int64)
        segment_indexes = np.minimum(
            frame_indexes * len(scores) // frame_count,
            len(scores) - 1,
        )
        frame_scores[start:end] = scores[segment_indexes]
    frame_scores.flush()
    del frame_scores


def _select_representative_clips(clip_features, gradient_details):
    features = np.asarray(clip_features, dtype=np.float32)
    selected = {}
    for segment_index, detail in gradient_details.items():
        start = detail["clip_start"]
        gradients = detail["gradients"]
        clip_features_in_segment = features[start:start + len(gradients)]
        contributions = np.abs(clip_features_in_segment * gradients).sum(axis=1)
        if not np.isfinite(contributions).all() or contributions.size == 0:
            logger.warning("No finite clip attribution for segment %s", segment_index)
            continue
        selected_clip_offset = int(np.argmax(contributions))
        selected[segment_index] = {
            "clip_index": start + selected_clip_offset,
            "feature_gradient": gradients[selected_clip_offset],
            "attribution_magnitude": float(contributions[selected_clip_offset]),
        }
    return selected


def _generate_heatmaps(
    video_path,
    c3d,
    selected_clips,
    scores,
    threshold,
    metadata,
    output_dir,
):
    if not selected_clips:
        return {}
    wanted_indexes = {entry["clip_index"] for entry in selected_clips.values()}
    overlays_by_clip = {}
    for clip_index, clip in enumerate(iter_video_clips(video_path)):
        if clip_index not in wanted_indexes:
            continue
        frame_rgb = clip[len(clip) // 2]
        overlays_by_clip[clip_index] = (clip, frame_rgb)
        if len(overlays_by_clip) == len(wanted_indexes):
            break

    heatmaps = {}
    for segment_index, entry in selected_clips.items():
        clip_index = entry["clip_index"]
        if clip_index not in overlays_by_clip:
            logger.warning("Source clip %s was not decoded for Grad-CAM", clip_index)
            continue
        clip, frame_rgb = overlays_by_clip[clip_index]
        overlay = explainability.make_gradcam_overlay(
            c3d,
            clip,
            torch.as_tensor(entry["feature_gradient"]),
            frame_rgb,
        )
        if overlay is None:
            continue
        filename = "segment-{:02d}.jpg".format(segment_index)
        image_path = os.path.join(output_dir, filename)
        if not cv2.imwrite(image_path, overlay):
            raise OSError("Could not save Grad-CAM overlay")
        frame_index = min(
            clip_index * CLIP_LENGTH + len(clip) // 2,
            metadata["frame_count"] - 1,
        )
        timestamp = frame_index / metadata["fps"]
        heatmaps[segment_index] = {
            "filename": filename,
            "frame_index": frame_index,
            "timestamp_seconds": round(timestamp, 3),
            "timestamp_label": _format_time(timestamp),
            "segment_score": float(scores[segment_index]),
            "threshold": float(threshold),
            "attribution_magnitude": entry["attribution_magnitude"],
            "width": metadata["width"],
            "height": metadata["height"],
        }
    return heatmaps


def _format_time(seconds):
    total_seconds = max(0, int(seconds))
    return "{:02d}:{:02d}".format(total_seconds // 60, total_seconds % 60)
