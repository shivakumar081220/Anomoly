import logging
import os
import shutil
import time
from datetime import datetime, timezone

import cv2

from backend.core.inference import full_video_pipeline
from backend.services import (
    output_service,
    video_service,
)
from backend.utils.file_utils import resolve_storage_path


logger = logging.getLogger(__name__)


def run_inference(video_path, output_path, models):
    return full_video_pipeline(
        video_path,
        output_video=output_path,
        model_instances=models,
    )


def process_analysis_job(
    app,
    job_id,
    explainability_requested=False,
    object_detection_requested=False,
    object_detection_all_frames=False,
):
    with app.app_context():
        record = video_service.get_analysis(job_id)
        if record is None:
            logger.error("Analysis job disappeared before processing: %s", job_id)
            return

        video_service.update_analysis(job_id, status="processing", error_message=None)
        output_relpath = video_service.analysis_artifact_relpath(
            record,
            "processed",
        )
        explainability_relpath = video_service.analysis_artifact_relpath(
            record,
            "explanations",
        )
        clips_relpath = video_service.analysis_artifact_relpath(record, "clips")
        evidence_relpath = video_service.analysis_artifact_relpath(record, "evidence")
        processing_started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.monotonic()
        output_path = None

        try:
            video_service.update_analysis(
                job_id,
                progress_stage="Preparing video and model",
            )
            _remove_evidence_files(app, evidence_relpath)
            if explainability_requested:
                _remove_explainability_files(app, explainability_relpath)
            _remove_clip_files(app, clips_relpath)
            input_path = resolve_storage_path(
                app.config["STORAGE_DIR"],
                record["original_relpath"],
            )
            output_path = resolve_storage_path(app.config["STORAGE_DIR"], output_relpath)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            video_service.update_analysis(
                job_id,
                progress_stage="Loading C3D and anomaly detector",
            )
            models = app.config["MODEL_LOADER"](app.config)
            video_service.update_analysis(
                job_id,
                progress_stage="Scoring 32 temporal model segments",
            )
            scores, threshold, is_anomaly, _ = app.config["INFERENCE_RUNNER"](
                input_path,
                output_path,
                models,
            )
            if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
                raise RuntimeError("Inference did not generate a processed video")
            base_processing_seconds = time.monotonic() - start_time
            result = output_service.build_result(
                scores,
                threshold,
                is_anomaly,
                record["duration"],
                base_processing_seconds,
            )
            result["base_processing_seconds"] = round(base_processing_seconds, 3)
            result["annotated_video"] = {"available": True}
            try:
                localization = app.config["TEMPORAL_LOCALIZATION_RUNNER"](
                    result["scores"],
                    result["threshold"],
                    result["is_anomaly"],
                    record["duration"],
                    config=app.config,
                )
                if not isinstance(localization, dict) or not localization.get("available"):
                    raise ValueError("Temporal localization returned invalid data")
                result["temporal_localization"] = localization
            except (
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                logger.exception("Temporal localization failed for job %s", job_id)
                result["temporal_localization"] = {
                    "available": False,
                    "status": "unavailable",
                    "intervals": [],
                    "limitations": [
                        "Temporal localization could not be generated; original anomaly scores are unchanged."
                    ],
                    "message": "Segment-level localization is unavailable.",
                }

            video_service.update_analysis(
                job_id,
                progress_stage="Classifying anomaly-associated activity",
            )
            activity_started = time.monotonic()
            try:
                activity_result = app.config["ACTIVITY_CLASSIFICATION_RUNNER"](
                    input_path,
                    result["scores"],
                    result["threshold"],
                    result["is_anomaly"],
                    config=app.config,
                )
                if not isinstance(activity_result, dict):
                    raise ValueError("Activity classifier returned invalid data")
                result["activity_classification"] = activity_result
            except (
                AttributeError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                cv2.error,
            ):
                logger.exception("Optional activity classification failed for job %s", job_id)
                result["activity_classification"] = {
                    "status": "unclassified",
                    "activity": None,
                    "confidence": None,
                    "model": None,
                    "reason": "Activity classification is unavailable.",
                }
            result["activity_classification_seconds"] = round(
                time.monotonic() - activity_started,
                3,
            )

            video_service.update_analysis(
                job_id,
                progress_stage="Classifying anomaly-associated events",
            )
            event_started = time.monotonic()
            try:
                event_result = app.config["EVENT_CLASSIFICATION_RUNNER"](
                    input_path,
                    result["scores"],
                    result["threshold"],
                    result["is_anomaly"],
                    config=app.config,
                )
                if not isinstance(event_result, dict):
                    raise ValueError("Event classifier returned invalid data")
                result["event_classification"] = event_result
            except (
                AttributeError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                cv2.error,
            ):
                logger.exception("Optional event classification failed for job %s", job_id)
                result["event_classification"] = {
                    "status": "unclassified",
                    "event_category": None,
                    "confidence": None,
                    "reason": "Event classification is unavailable.",
                    "model_version": None,
                    "dataset_versions": {},
                    "confidence_is_calibrated": False,
                }
            if result["event_classification"].get("status") not in (
                "classified",
                "unclassified",
            ):
                logger.error("Optional event classifier returned an invalid status for job %s", job_id)
                result["event_classification"] = {
                    "status": "unclassified",
                    "event_category": None,
                    "confidence": None,
                    "reason": "Event classification returned invalid data.",
                    "model_version": None,
                    "dataset_versions": {},
                    "confidence_is_calibrated": False,
                }
            result["event_classification_seconds"] = round(
                time.monotonic() - event_started,
                3,
            )

            object_result = {
                "status": "disabled",
                "detections": [],
                "frames_processed": 0,
                "all_frames": bool(object_detection_all_frames),
                "message": "Object detection was not requested for this analysis.",
            }
            object_detection_started = time.monotonic()
            if object_detection_requested:
                video_service.update_analysis(
                    job_id,
                    progress_stage="Detecting objects in selected video frames",
                )
                try:
                    object_result = app.config["OBJECT_DETECTION_RUNNER"](
                        input_path,
                        result["scores"],
                        result["threshold"],
                        result["is_anomaly"],
                        all_frames=object_detection_all_frames,
                        config=app.config,
                    )
                    if not isinstance(object_result, dict):
                        raise ValueError("Object detector returned invalid data")
                    if object_result.get("status") not in ("completed", "unavailable"):
                        raise ValueError("Object detector returned an invalid status")
                except (
                    ImportError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                    cv2.error,
                ):
                    logger.exception("Optional object detection failed for job %s", job_id)
                    object_result = {
                        "status": "unavailable",
                        "detections": [],
                        "frames_processed": 0,
                        "all_frames": bool(object_detection_all_frames),
                        "message": "Object detection is unavailable.",
                    }

                object_result["processing_seconds"] = round(
                    time.monotonic() - object_detection_started,
                    3,
                )
                object_result["annotation_seconds"] = 0.0
                associated_objects = any(
                    detection.get("anomaly_associated") and detection.get("objects")
                    for detection in object_result.get("detections", [])
                )
                if object_result.get("status") == "completed" and associated_objects:
                    video_service.update_analysis(
                        job_id,
                        progress_stage="Annotating anomaly-associated objects",
                    )
                    annotation_started = time.monotonic()
                    try:
                        app.config["OBJECT_VIDEO_ANNOTATOR"](
                            input_path,
                            output_path,
                            result["scores"],
                            result["threshold"],
                            result["is_anomaly"],
                            object_result,
                            app.config,
                        )
                        object_result["annotation_status"] = "completed"
                    except (OSError, RuntimeError, TypeError, ValueError, cv2.error):
                        logger.exception(
                            "Object overlay generation failed for job %s",
                            job_id,
                        )
                        object_result["annotation_status"] = "unavailable"
                        object_result["annotation_message"] = (
                            "Object detections are available, but video annotation failed."
                        )
                    object_result["annotation_seconds"] = round(
                        time.monotonic() - annotation_started,
                        3,
                    )
                else:
                    object_result["annotation_status"] = "not_required"
            result["object_detection"] = object_result

            video_service.update_analysis(
                job_id,
                progress_stage="Grouping suspicious model segments",
            )
            clips_path = resolve_storage_path(
                app.config["STORAGE_DIR"],
                clips_relpath,
            )
            video_service.update_analysis(
                job_id,
                progress_stage="Extracting padded anomaly clips",
            )
            try:
                result["anomaly_clips"] = app.config["ANOMALY_CLIP_RUNNER"](
                    input_path,
                    clips_path,
                    result["scores"],
                    result["threshold"],
                    result["is_anomaly"],
                    record["duration"],
                    record["filename"],
                    merge_tolerance_seconds=app.config[
                        "ANOMALY_CLIP_MERGE_TOLERANCE_SECONDS"
                    ],
                    minimum_duration_seconds=app.config[
                        "ANOMALY_CLIP_MINIMUM_DURATION_SECONDS"
                    ],
                    padding_seconds=app.config["ANOMALY_CLIP_PADDING_SECONDS"],
                    video_crf=app.config["ANOMALY_CLIP_VIDEO_CRF"],
                )
                if not isinstance(result["anomaly_clips"], dict):
                    raise ValueError("Anomaly clip runner returned invalid data")
            except (OSError, ValueError, RuntimeError):
                logger.exception("Anomaly clip generation failed for job %s", job_id)
                _remove_clip_files(app, clips_relpath)
                result["anomaly_clips"] = {
                    "enabled": True,
                    "available": False,
                    "event_count": 0,
                    "events": [],
                    "archive_available": False,
                    "message": (
                        "Anomaly clips could not be generated. The model result "
                        "and processed video remain available."
                    ),
                }
            if explainability_requested:
                video_service.update_analysis(
                    job_id,
                    progress_stage="Generating Grad-CAM evidence",
                )
                explainability_path = resolve_storage_path(
                    app.config["STORAGE_DIR"],
                    explainability_relpath,
                )
                os.makedirs(explainability_path, exist_ok=True)
                try:
                    explanation = app.config["EXPLAINABILITY_RUNNER"](
                        input_path,
                        models,
                        result["scores"],
                        result["threshold"],
                        result["is_anomaly"],
                        explainability_path,
                    )
                    if not isinstance(explanation, dict):
                        raise ValueError("Explainability runner returned invalid data")
                    result["explainability"] = explanation
                except (OSError, ValueError, RuntimeError, cv2.error):
                    logger.exception("Explainability generation failed for job %s", job_id)
                    _remove_explainability_files(app, explainability_relpath)
                    result["explainability"] = {
                        "enabled": True,
                        "available": False,
                        "message": (
                            "Explainability could not be generated. The anomaly "
                            "result and processed video are still available."
                        ),
                    }
            video_service.update_analysis(
                job_id,
                progress_stage="Extracting representative evidence frames",
            )
            evidence_path = resolve_storage_path(
                app.config["STORAGE_DIR"],
                evidence_relpath,
            )
            try:
                evidence = app.config["EVIDENCE_EXTRACTION_RUNNER"](
                    input_path,
                    result["temporal_localization"],
                    result["scores"],
                    evidence_path,
                    config=app.config,
                )
                if not isinstance(evidence, dict) or not evidence.get("available"):
                    raise ValueError("Evidence extraction returned invalid data")
                result["evidence"] = evidence
            except (
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                cv2.error,
            ):
                logger.exception("Evidence extraction failed for job %s", job_id)
                _remove_evidence_files(app, evidence_relpath)
                result["evidence"] = {
                    "available": False,
                    "status": "unavailable",
                    "frame_count": 0,
                    "frames": [],
                    "message": "Representative evidence frames could not be extracted.",
                }
            try:
                result["incident_explanations"] = app.config[
                    "INCIDENT_EXPLANATION_BUILDER"
                ](
                    result["temporal_localization"],
                    result["evidence"],
                    result["event_classification"],
                )
            except (KeyError, TypeError, ValueError):
                logger.exception("Incident explanations failed for job %s", job_id)
                result["incident_explanations"] = []
            _attach_event_heatmaps(result)
            result["processing_seconds"] = round(time.monotonic() - start_time, 3)
            result["optional_enrichment_seconds"] = round(
                max(0, time.monotonic() - start_time - base_processing_seconds),
                3,
            )
            processing_completed_at = datetime.now(timezone.utc).isoformat()
            try:
                report = app.config["INCIDENT_REPORT_BUILDER"](
                    job_id=job_id,
                    filename=record["filename"],
                    video_metadata={
                        "duration": record["duration"],
                        "fps": record["fps"],
                        "width": record["width"],
                        "height": record["height"],
                    },
                    result=result,
                    model_checkpoints={
                        "c3d": app.config["C3D_WEIGHTS_PATH"],
                        "anomaly_detector": app.config["DETECTOR_WEIGHTS_PATH"],
                    },
                    processing_started_at=processing_started_at,
                    processing_completed_at=processing_completed_at,
                )
                report_path = resolve_storage_path(
                    app.config["STORAGE_DIR"],
                    evidence_relpath + "/incident_report.json",
                )
                app.config["INCIDENT_REPORT_WRITER"](report, report_path)
                result["incident_report"] = {
                    "available": True,
                    "filename": "incident_report.json",
                }
            except (KeyError, OSError, TypeError, ValueError):
                logger.exception("Incident report generation failed for job %s", job_id)
                result["incident_report"] = {
                    "available": False,
                    "message": "The downloadable incident report could not be generated.",
                }
            video_service.update_analysis(
                job_id,
                status="completed",
                progress_stage="Analysis complete",
                processed_relpath=output_relpath,
                result_json=result,
                processing_seconds=result["processing_seconds"],
            )
        except Exception:
            logger.exception("Analysis job failed: %s", job_id)
            try:
                if output_path and os.path.isfile(output_path):
                    os.remove(output_path)
            except OSError:
                logger.exception("Could not remove failed processed video for %s", job_id)
            try:
                _remove_clip_files(app, clips_relpath)
            except OSError:
                logger.exception("Could not remove failed anomaly clips for %s", job_id)
            try:
                _remove_explainability_files(app, explainability_relpath)
            except OSError:
                logger.exception("Could not remove failed Grad-CAM files for %s", job_id)
            try:
                _remove_evidence_files(app, evidence_relpath)
            except OSError:
                logger.exception("Could not remove failed evidence files for %s", job_id)
            video_service.update_analysis(
                job_id,
                status="failed",
                progress_stage="Analysis failed",
                error_message="Video analysis failed. Check the server log for details.",
                processing_seconds=round(time.monotonic() - start_time, 3),
            )


def _remove_explainability_files(app, relative_path):
    path = resolve_storage_path(app.config["STORAGE_DIR"], relative_path)
    if os.path.isdir(path):
        shutil.rmtree(path)


def _remove_clip_files(app, relative_path):
    path = resolve_storage_path(app.config["STORAGE_DIR"], relative_path)
    if os.path.isdir(path):
        shutil.rmtree(path)


def _remove_evidence_files(app, relative_path):
    path = resolve_storage_path(app.config["STORAGE_DIR"], relative_path)
    if os.path.isdir(path):
        shutil.rmtree(path)


def _attach_event_heatmaps(result):
    clips = result.get("anomaly_clips") or {}
    explanation = result.get("explainability") or {}
    if not clips.get("available") or not explanation.get("available"):
        return
    by_index = {
        segment["segment_index"]: segment["heatmap"]
        for segment in explanation.get("segments", [])
        if segment.get("heatmap")
    }
    for event in clips.get("events", []):
        event["heatmaps"] = [
            {
                "segment_index": index,
                "filename": by_index[index]["filename"],
                "timestamp_seconds": by_index[index]["timestamp_seconds"],
                "timestamp_label": by_index[index]["timestamp_label"],
                "segment_score": by_index[index]["segment_score"],
                "threshold": by_index[index]["threshold"],
            }
            for index in event.get("segment_indexes", [])
            if index in by_index
        ]
