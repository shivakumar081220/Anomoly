import json
import math
import os

import cv2
import numpy as np


GENERAL_SCORE_THRESHOLD = 0.55
UNKNOWN_ANOMALY_PEAK_THRESHOLD = 0.70
MIN_CONSECUTIVE_SEGMENTS = 2
SEMANTIC_AVAILABILITY_STATUSES = frozenset(
    {
        "AVAILABLE",
        "NOT_CONFIGURED",
        "MODEL_NOT_FOUND",
        "DEPENDENCY_UNAVAILABLE",
        "INFERENCE_FAILED",
        "DISABLED",
    }
)


def build_semantic_unavailable_result(availability_status, reason):
    unavailable_statuses = SEMANTIC_AVAILABILITY_STATUSES - {"AVAILABLE"}
    if availability_status not in unavailable_statuses:
        raise ValueError("Invalid semantic availability status")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A semantic unavailability reason is required")
    return {
        "status": "unavailable",
        "availability_status": availability_status,
        "available": False,
        "description": None,
        "confidence": None,
        "confidence_is_calibrated": False,
        "reason": reason,
        "limitations": [
            "Semantic recognition is optional and does not affect learned anomaly scoring."
        ],
    }


def validate_semantic_event_result(semantic_result):
    if not isinstance(semantic_result, dict):
        raise ValueError("Semantic event runner returned invalid data")
    required_fields = {"status", "available", "description", "confidence"}
    if not required_fields.issubset(semantic_result):
        raise ValueError("Semantic event runner returned incomplete data")
    if semantic_result["status"] not in {"classified", "unavailable"}:
        raise ValueError("Semantic event runner returned an invalid status")
    if not isinstance(semantic_result["available"], bool):
        raise ValueError("Semantic event runner returned an invalid availability flag")

    result = dict(semantic_result)
    description = result["description"]
    confidence = result["confidence"]
    if description is not None and not isinstance(description, str):
        raise ValueError("Semantic event description must be text or null")
    if confidence is not None:
        if isinstance(confidence, (bool, np.bool_)) or not isinstance(
            confidence, (int, float, np.integer, np.floating)
        ):
            raise ValueError("Semantic confidence must be numeric or null")
        confidence = float(confidence)
        if not math.isfinite(confidence):
            raise ValueError("Semantic confidence must be finite")
        result["confidence"] = confidence

    if result["status"] == "classified":
        if not result["available"] or not isinstance(description, str) or not description.strip():
            raise ValueError("Classified semantic results require an available description")
        if result.get("availability_status", "AVAILABLE") != "AVAILABLE":
            raise ValueError("Classified semantic result has an inconsistent status")
        result["availability_status"] = "AVAILABLE"
    else:
        if result["available"] or description is not None or confidence is not None:
            raise ValueError("Unavailable semantic results cannot contain a classification")
        availability_status = result.get("availability_status", "NOT_CONFIGURED")
        if availability_status not in SEMANTIC_AVAILABILITY_STATUSES - {"AVAILABLE"}:
            raise ValueError("Semantic event runner returned an invalid availability status")
        if not isinstance(result.get("reason"), str) or not result["reason"].strip():
            raise ValueError("Unavailable semantic results require a reason")
        result["availability_status"] = availability_status

    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Semantic event runner returned non-serializable data") from error
    return result


def _validate_semantic_inputs(video_path, learned_scores, learned_threshold, duration):
    if not isinstance(video_path, (str, os.PathLike)):
        raise TypeError("Semantic video path must be a string or path")
    path_value = os.fspath(video_path)
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError("Semantic video path is required")

    try:
        scores = np.asarray(learned_scores)
    except (TypeError, ValueError) as error:
        raise ValueError("Learned scores must be a numeric sequence") from error
    if (
        scores.ndim != 1
        or scores.size == 0
        or not np.issubdtype(scores.dtype, np.number)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Learned scores must be a non-empty finite numeric sequence")

    for name, value in (
        ("learned threshold", learned_threshold),
        ("video duration", duration),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError("{} must be numeric".format(name.capitalize()))
        if not math.isfinite(float(value)):
            raise ValueError("{} must be finite".format(name.capitalize()))
    if float(duration) <= 0:
        raise ValueError("Video duration must be positive")


def _robust_normalize(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values)
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    scale = max(6.0 * mad, float(np.percentile(finite, 90) - median) * 0.5, 1e-6)
    normalized = (values - median) / scale
    return np.clip(normalized, 0.0, 1.0)


def _segment_frame_positions(frame_count, segment_count):
    positions = []
    for index in range(segment_count):
        start = int(index * frame_count / segment_count)
        end = max(start + 1, int((index + 1) * frame_count / segment_count))
        positions.append((start, min(end - 1, frame_count - 1)))
    return positions


def _decode_segment_frames(video_path, segment_count):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not decode the source video")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count <= 0 or not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video has missing or invalid FPS or frame count")

    frames = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
            index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError("No decodable video frames were found")

    decoded_count = len(frames)
    positions = _segment_frame_positions(decoded_count, segment_count)
    return frames, fps, positions


def analyze_general_temporal(video_path, learned_scores, learned_threshold, duration):
    learned_scores = np.asarray(learned_scores, dtype=np.float64).reshape(-1)
    segment_count = max(1, len(learned_scores))
    frames, fps, positions = _decode_segment_frames(video_path, segment_count)

    segment_motion = []
    segment_scene_change = []
    previous_gray = None
    frame_position = 0
    segment_index = 0

    for frame in frames:
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if previous_gray is not None:
            difference = cv2.absdiff(gray, previous_gray)
            raw_motion = float(np.mean(difference) / 255.0)
            raw_scene = float(np.percentile(difference, 95) / 255.0)
        else:
            raw_motion = 0.0
            raw_scene = 0.0
        while segment_index < len(positions) - 1 and frame_position > positions[segment_index][1]:
            segment_index += 1
        if segment_index >= len(segment_motion):
            segment_motion.append([])
            segment_scene_change.append([])
        segment_motion[segment_index].append(raw_motion)
        segment_scene_change[segment_index].append(raw_scene)
        previous_gray = gray
        frame_position += 1

    motion_values = np.asarray(
        [float(np.mean(values)) if values else 0.0 for values in segment_motion],
        dtype=np.float64,
    )
    scene_values = np.asarray(
        [float(np.max(values)) if values else 0.0 for values in segment_scene_change],
        dtype=np.float64,
    )
    if len(motion_values) < segment_count:
        motion_values = np.pad(motion_values, (0, segment_count - len(motion_values)))
    if len(scene_values) < segment_count:
        scene_values = np.pad(scene_values, (0, segment_count - len(scene_values)))

    motion_score = _robust_normalize(motion_values)
    scene_score = _robust_normalize(scene_values)
    general_scores = np.clip(
        0.70 * motion_score + 0.30 * scene_score,
        0.0,
        1.0,
    )

    intervals = []
    active = False
    start = None
    for index, score in enumerate(general_scores):
        if not active and score >= GENERAL_SCORE_THRESHOLD:
            active = True
            start = index
        elif active and score < GENERAL_SCORE_THRESHOLD:
            end = index - 1
            if end >= start:
                intervals.append((start, end))
            active = False
            start = None
    if active and start is not None:
        intervals.append((start, len(general_scores) - 1))

    sustained = []
    for start, end in intervals:
        if end - start + 1 >= MIN_CONSECUTIVE_SEGMENTS:
            sustained.append((start, end))

    peak = float(np.max(general_scores)) if general_scores.size else 0.0
    mean = float(np.mean(general_scores)) if general_scores.size else 0.0
    learned_values = np.asarray(learned_scores, dtype=np.float64).reshape(-1)
    learned_peak_crossed = (
        learned_values.size > 0
        and float(np.max(learned_values)) >= float(learned_threshold)
    )
    unknown_event = bool(
        not learned_peak_crossed
        and sustained
        and peak >= UNKNOWN_ANOMALY_PEAK_THRESHOLD
    )

    localized = []
    segment_duration = float(duration) / segment_count
    for start, end in sustained:
        start_seconds = start * segment_duration
        end_seconds = (end + 1) * segment_duration
        localized.append(
            {
                "start_seconds": round(max(0.0, start_seconds), 3),
                "end_seconds": round(min(float(duration), end_seconds), 3),
                "maximum_score": round(float(np.max(general_scores[start:end + 1])), 6),
                "average_score": round(float(np.mean(general_scores[start:end + 1])), 6),
                "segment_indexes": list(range(start, end + 1)),
            }
        )

    status = "potential_unknown_anomaly" if unknown_event else "insufficient_evidence"
    return {
        "status": status,
        "available": True,
        "scores": general_scores.tolist(),
        "motion_scores": motion_score.tolist(),
        "scene_change_scores": scene_score.tolist(),
        "threshold": GENERAL_SCORE_THRESHOLD,
        "peak_score": round(peak, 6),
        "mean_score": round(mean, 6),
        "motion_component": "robust pixel-motion deviation",
        "scene_change_component": "robust 95th-percentile frame-difference deviation",
        "combination": "0.70 * motion_score + 0.30 * scene_change_score",
        "intervals": localized,
        "unknown_event_flag": unknown_event,
        "limitations": [
            "General temporal scores are not calibrated probabilities.",
            "Fast normal motion or camera movement can be elevated.",
            "No fixed event category is inferred from this component.",
            "The result requires human or additional semantic review.",
        ],
    }


def analyze_semantic_event(video_path, learned_scores, learned_threshold, duration):
    _validate_semantic_inputs(
        video_path,
        learned_scores,
        learned_threshold,
        duration,
    )
    model_path = os.environ.get("ANOMOLOY_OPEN_VOCAB_MODEL_PATH")
    if model_path and not os.path.isfile(model_path):
        return build_semantic_unavailable_result(
            "MODEL_NOT_FOUND",
            "Configured semantic model weights were not found.",
        )
    return build_semantic_unavailable_result(
        "NOT_CONFIGURED",
        "No implemented open-vocabulary model runner is configured.",
    )


def build_overall_assessment(
    learned_is_anomaly,
    learned_threshold,
    learned_scores,
    general_result,
    semantic_result,
    event_classification,
):
    learned_values = np.asarray(learned_scores, dtype=np.float64).reshape(-1)
    learned_peak = (
        float(np.max(learned_values))
        if learned_values.size > 0
        else 0.0
    )
    semantic_classified = (
        isinstance(semantic_result, dict)
        and semantic_result.get("status") == "classified"
        and semantic_result.get("description")
    )
    event_classified = (
        isinstance(event_classification, dict)
        and event_classification.get("status") == "classified"
        and event_classification.get("event_category")
    )

    if learned_is_anomaly:
        if event_classified:
            status = "known_event_with_anomaly_signal"
            label = "Known event detected"
        else:
            status = "potential_unknown_anomaly"
            label = "Potential unknown anomaly"
        confidence = "moderate" if learned_peak >= float(learned_threshold) else "low"
        explanation = (
            "The existing learned detector crossed its threshold. "
            "This is a model signal, not a calibrated certainty."
        )
    elif general_result and general_result.get("unknown_event_flag"):
        status = "potential_unknown_anomaly"
        label = "Potential unknown anomaly"
        confidence = "moderate"
        explanation = (
            "The learned detector did not strongly classify the video, but the "
            "general temporal analysis found sustained unusual motion or scene changes."
        )
    else:
        status = "insufficient_evidence"
        label = "No strong anomaly evidence"
        confidence = "low"
        explanation = (
            "Neither the existing detector nor the general temporal component "
            "produced strong sustained evidence."
        )

    if semantic_classified:
        label = "Known event description available"
        explanation += " A separate semantic event description is available."

    return {
        "status": status,
        "label": label,
        "confidence_level": confidence,
        "explanation": explanation,
        "known_event_detected": bool(event_classified),
        "potential_unknown_anomaly": status == "potential_unknown_anomaly",
        "semantic_description_available": semantic_classified,
        "limitations": [
            "This assessment is not calibrated.",
            "Unknown-event detection can produce false positives.",
            "Known event labels are separate from unknown anomaly detection.",
        ],
    }
