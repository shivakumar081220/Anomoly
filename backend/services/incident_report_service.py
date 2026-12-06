"""Structured, non-causal incident report generation."""

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


REPORT_LIMITATIONS = [
    "Temporal intervals are estimates from the detector's 32 smoothed segment scores.",
    "Projected frame values do not represent independent frame-level anomaly predictions.",
    "Anomaly scores and event-classifier confidence are not calibrated probabilities.",
    "Event categories are optional model predictions, not verified descriptions or causes.",
    "Evidence images are representative source frames and do not establish responsibility.",
    "Automated detection requires human review and does not establish cause or responsibility.",
]


def build_incident_report(
    job_id,
    filename,
    video_metadata,
    result,
    model_checkpoints,
    processing_started_at,
    processing_completed_at,
):
    localization = result.get("temporal_localization") or {}
    evidence = result.get("evidence") or {}
    explainability = result.get("explainability") or {}
    intervals = localization.get("intervals")
    if not isinstance(intervals, list):
        intervals = result.get("suspicious_intervals")
    interval_count = len(intervals) if isinstance(intervals, list) else None
    source_frame_count = evidence.get("source_frame_count")
    if source_frame_count is None:
        source_frame_count = round(video_metadata["duration"] * video_metadata["fps"])
    classification = result.get("event_classification") or {
        "status": "unclassified",
        "event_category": None,
        "confidence": None,
        "reason": "No event-classification result is available.",
        "model_version": None,
        "dataset_versions": {},
        "confidence_is_calibrated": False,
    }
    incident_explanations = result.get("incident_explanations") or []
    model_versions = {
        "c3d": {
            "version": None,
            "checkpoint": _checkpoint_name(model_checkpoints.get("c3d")),
        },
        "binary_anomaly_detector": {
            "version": None,
            "checkpoint": _checkpoint_name(
                model_checkpoints.get("anomaly_detector")
            ),
        },
        "event_classifier": {
            "version": classification.get("model_version"),
            "dataset_versions": classification.get("dataset_versions", {}),
        },
    }
    evidence_frames = [
        {
            "filename": item["filename"],
            "url": "/api/videos/evidence/{}/{}".format(job_id, item["filename"]),
            "timestamp_seconds": item["timestamp_seconds"],
            "timestamp_label": item["timestamp_label"],
            "frame_index": item["frame_index"],
            "segment_index": item["segment_index"],
            "segment_score": item["segment_score"],
            "event_ids": item["event_ids"],
        }
        for item in evidence.get("frames", [])
    ]

    return {
        "schema_version": 1,
        "report_id": job_id,
        "analysis_id": job_id,
        "analysis_date": processing_completed_at,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "detection_summary": (
            "The existing anomaly detector classified this video as abnormal."
            if result["is_anomaly"]
            else "The existing anomaly detector classified this video as normal."
        ),
        "human_review_disclaimer": (
            "Automated detection is decision support and requires human review; "
            "it does not establish cause or responsibility."
        ),
        "processing": {
            "started_at": processing_started_at,
            "completed_at": processing_completed_at,
            "duration_seconds": result.get("processing_seconds"),
        },
        "video": {
            "filename": filename,
            "duration_seconds": video_metadata["duration"],
            "fps": video_metadata["fps"],
            "width": video_metadata["width"],
            "height": video_metadata["height"],
            "frame_count": source_frame_count,
        },
        "anomaly": {
            "status": result["status"],
            "is_anomaly": result["is_anomaly"],
            "overall_score": result["anomaly_score"],
            "peak_observed_score": result["anomaly_score"],
            "mean_segment_score": _mean_segment_score(result.get("scores")),
            "detected_interval_count": interval_count,
            "threshold": result["threshold"],
            "segment_scores": result["scores"],
            "temporal_localization": {
                "method": localization.get("method"),
                "segment_count": localization.get("segment_count"),
                "timestamp_resolution_seconds": localization.get(
                    "timestamp_resolution_seconds"
                ),
                "intervals": localization.get("intervals", []),
            },
        },
        "event_classification": classification,
        "evidence": {
            "available": bool(evidence.get("available")),
            "frames": evidence_frames,
        },
        "incident_explanations": incident_explanations,
        "model_versions": model_versions,
        "limitations_and_uncertainty": list(
            dict.fromkeys(
                REPORT_LIMITATIONS
                + localization.get("limitations", [])
                + explainability.get("limitations", [])
            )
        ),
    }


def write_incident_report(report, report_path):
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=destination.name + ".",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file_obj:
            json.dump(report, file_obj, ensure_ascii=False, indent=2, allow_nan=False)
            file_obj.write("\n")
        os.replace(temporary_path, destination)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise
    return destination


def _checkpoint_name(path):
    return os.path.basename(path) if path else None


def _mean_segment_score(scores):
    if not isinstance(scores, (list, tuple)):
        return None
    finite_scores = []
    for score in scores:
        if isinstance(score, bool):
            continue
        try:
            value = float(score)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            finite_scores.append(value)
    return sum(finite_scores) / len(finite_scores) if finite_scores else None
