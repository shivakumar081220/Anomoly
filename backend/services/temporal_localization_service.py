"""Temporal interval and representative-frame extraction from detector scores."""

import math
import os

import cv2
import numpy as np

from backend.services.anomaly_clip_service import build_anomaly_events


LOCALIZATION_LIMITATIONS = [
    "The anomaly detector emits a fixed set of 32 smoothed temporal segment scores.",
    "Interval boundaries are approximate at the detector segment resolution, not frame-accurate.",
    "Frame evidence is sampled from suspicious segments; it is not an independent frame-level prediction.",
    "Anomaly scores are not calibrated probabilities and do not establish cause, intent, or responsibility.",
]


def localize_anomalies(scores, threshold, is_anomaly, duration, config=None):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")
    threshold = float(threshold)
    duration = float(duration)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Anomaly threshold must be finite and between zero and one")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration must be positive and finite")

    config = config or {}
    merge_tolerance = config.get(
        "TEMPORAL_LOCALIZATION_MERGE_TOLERANCE_SECONDS",
        0.5,
    )
    minimum_duration = config.get(
        "TEMPORAL_LOCALIZATION_MINIMUM_DURATION_SECONDS",
        0.0,
    )
    detected_intervals = build_anomaly_events(
        values,
        threshold,
        bool(is_anomaly),
        duration,
        merge_tolerance_seconds=merge_tolerance,
        minimum_duration_seconds=minimum_duration,
        padding_seconds=0.0,
    )
    intervals = []
    for event in detected_intervals:
        intervals.append(
            {
                "event_id": event["event_id"],
                "start_seconds": event["start_seconds"],
                "end_seconds": event["end_seconds"],
                "start_label": event["start_timestamp"],
                "end_label": event["end_timestamp"],
                "start_timestamp": event["start_timestamp"],
                "end_timestamp": event["end_timestamp"],
                "duration_seconds": event["duration_seconds"],
                "maximum_score": event["maximum_score"],
                "average_score": event["average_score"],
                "threshold": event["threshold"],
                "contributing_segments": event["contributing_segments"],
                "segment_indexes": event["segment_indexes"],
                "timestamp_resolution_seconds": event[
                    "timestamp_resolution_seconds"
                ],
                "explanation": event["explanation"],
            }
        )

    return {
        "available": True,
        "status": "completed",
        "method": "smoothed C3D/binary-detector segment scores",
        "segment_count": int(values.size),
        "timestamp_resolution_seconds": round(duration / values.size, 6),
        "threshold": threshold,
        "intervals": intervals,
        "limitations": list(LOCALIZATION_LIMITATIONS),
    }


def extract_evidence_frames(
    video_path,
    localization,
    scores,
    output_dir,
    config=None,
):
    config = config or {}
    max_evidence_count = config.get("TEMPORAL_EVIDENCE_MAX_FRAMES", 12)
    jpeg_quality = config.get("TEMPORAL_EVIDENCE_JPEG_QUALITY", 88)
    if (
        isinstance(max_evidence_count, bool)
        or not isinstance(max_evidence_count, int)
        or not 1 <= max_evidence_count <= 64
    ):
        raise ValueError("Maximum evidence-frame count must be between 1 and 64")
    if (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not 1 <= jpeg_quality <= 100
    ):
        raise ValueError("Evidence JPEG quality must be between 1 and 100")
    if not isinstance(localization, dict) or not localization.get("available"):
        raise ValueError("Available temporal localization data is required")

    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    intervals = localization.get("intervals")
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")
    if not isinstance(intervals, list):
        raise ValueError("Temporal localization intervals are invalid")

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not decode the source video for evidence")

    evidence = []
    output_directory_created = False
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            not math.isfinite(fps)
            or fps <= 0
            or frame_count <= 0
            or width <= 0
            or height <= 0
        ):
            raise ValueError("Video has missing or invalid FPS, dimensions, or frame count")

        if not intervals:
            os.makedirs(output_dir, exist_ok=False)
            output_directory_created = True
            return {
                "available": True,
                "status": "completed",
                "frame_count": 0,
                "source_frame_count": frame_count,
                "maximum_frame_count": max_evidence_count,
                "jpeg_quality": jpeg_quality,
                "frames": [],
                "message": "No suspicious intervals were available for evidence sampling.",
            }

        candidates = []
        for interval in intervals:
            event_id = interval.get("event_id")
            indexes = interval.get("segment_indexes")
            if (
                not isinstance(event_id, str)
                or not isinstance(indexes, list)
                or not indexes
            ):
                raise ValueError("A suspicious interval is missing its segment metadata")
            for segment_index in indexes:
                if (
                    isinstance(segment_index, bool)
                    or not isinstance(segment_index, int)
                    or not 0 <= segment_index < values.size
                ):
                    raise ValueError(
                        "A suspicious interval contains an invalid segment index"
                    )
                frame_index = min(
                    frame_count - 1,
                    int((segment_index + 0.5) * frame_count / values.size),
                )
                candidates.append(
                    {
                        "event_id": event_id,
                        "segment_index": segment_index,
                        "frame_index": frame_index,
                        "timestamp_seconds": round(frame_index / fps, 3),
                        "score": float(values[segment_index]),
                    }
                )

        best_by_event = {}
        for candidate in candidates:
            previous = best_by_event.get(candidate["event_id"])
            if previous is None or (
                candidate["score"],
                -candidate["segment_index"],
            ) > (
                previous["score"],
                -previous["segment_index"],
            ):
                best_by_event[candidate["event_id"]] = candidate

        selected_by_frame = {}
        prioritized = sorted(
            best_by_event.values(),
            key=lambda item: (-item["score"], item["frame_index"]),
        ) + sorted(
            candidates,
            key=lambda item: (
                -item["score"],
                item["frame_index"],
                item["segment_index"],
            ),
        )
        for candidate in prioritized:
            existing = selected_by_frame.get(candidate["frame_index"])
            if existing is not None:
                if candidate["event_id"] not in existing["event_ids"]:
                    existing["event_ids"].append(candidate["event_id"])
                continue
            if len(selected_by_frame) >= max_evidence_count:
                continue
            selected_by_frame[candidate["frame_index"]] = {
                **candidate,
                "event_ids": [candidate["event_id"]],
            }

        os.makedirs(output_dir, exist_ok=False)
        output_directory_created = True
        for frame_index, selected in sorted(selected_by_frame.items()):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                raise ValueError("Could not seek to a selected evidence frame")
            has_frame, frame = capture.read()
            if not has_frame or frame is None:
                raise ValueError("Could not read a selected evidence frame")
            filename = "evidence-{:03d}.jpg".format(len(evidence) + 1)
            image_path = os.path.join(output_dir, filename)
            if not cv2.imwrite(
                image_path,
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            ):
                raise OSError("Could not save an evidence frame")
            evidence.append(
                {
                    "filename": filename,
                    "frame_index": int(frame_index),
                    "timestamp_seconds": selected["timestamp_seconds"],
                    "timestamp_label": _format_timestamp(
                        selected["timestamp_seconds"]
                    ),
                    "segment_index": selected["segment_index"],
                    "segment_score": selected["score"],
                    "event_ids": selected["event_ids"],
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
            )
    except Exception:
        if output_directory_created:
            for filename in os.listdir(output_dir):
                image_path = os.path.join(output_dir, filename)
                if os.path.isfile(image_path):
                    os.remove(image_path)
            os.rmdir(output_dir)
        raise
    finally:
        capture.release()

    return {
        "available": True,
        "status": "completed",
        "frame_count": len(evidence),
        "source_frame_count": frame_count,
        "maximum_frame_count": max_evidence_count,
        "jpeg_quality": jpeg_quality,
        "frames": evidence,
        "message": (
            "Representative source frames sampled from the highest-scoring "
            "suspicious segments."
        ),
    }


def build_incident_explanations(localization, evidence, event_classification):
    evidence_by_event = {}
    for frame in evidence.get("frames", []):
        for event_id in frame.get("event_ids", []):
            evidence_by_event.setdefault(event_id, []).append(frame)

    classification = event_classification or {}
    classification_segment = classification.get("segment_index")
    explanations = []
    for interval in localization.get("intervals", []):
        segment_indexes = interval.get("segment_indexes", [])
        linked_classification = (
            classification
            if classification_segment in segment_indexes
            else {
                "status": "unclassified",
                "event_category": None,
                "confidence": None,
                "reason": (
                    "No event-classifier prediction was associated with this interval."
                ),
                "model_version": classification.get("model_version"),
                "confidence_is_calibrated": False,
            }
        )
        explanations.append(
            {
                "event_id": interval["event_id"],
                "start_seconds": interval["start_seconds"],
                "end_seconds": interval["end_seconds"],
                "duration_seconds": interval["duration_seconds"],
                "maximum_score": interval["maximum_score"],
                "average_score": interval["average_score"],
                "event_classification": linked_classification,
                "evidence_frames": evidence_by_event.get(interval["event_id"], []),
                "explanation": (
                    "This interval contains one or more smoothed detector segment "
                    "scores at or above the configured threshold. It is a model "
                    "localization estimate, not a verified account of the event."
                ),
                "limitations": list(localization.get("limitations", [])),
            }
        )
    return explanations


def _format_timestamp(seconds):
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, whole_seconds = divmod(remainder, 60)
    if hours:
        return "{:02d}:{:02d}:{:02d}".format(hours, minutes, whole_seconds)
    return "{:02d}:{:02d}".format(minutes, whole_seconds)
