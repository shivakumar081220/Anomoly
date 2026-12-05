import logging
import os
import shutil
import time

import cv2

from backend.core.inference import full_video_pipeline
from backend.services import (
    anomaly_clip_service,
    explainability_service,
    model_service,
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


def process_analysis_job(app, job_id, explainability_requested=False):
    with app.app_context():
        record = video_service.get_analysis(job_id)
        if record is None:
            logger.error("Analysis job disappeared before processing: %s", job_id)
            return

        video_service.update_analysis(job_id, status="processing", error_message=None)
        output_relpath = "processed/{}.mp4".format(job_id)
        explainability_relpath = "explanations/{}".format(job_id)
        clips_relpath = "clips/{}".format(job_id)
        start_time = time.monotonic()
        output_path = None

        try:
            video_service.update_analysis(
                job_id,
                progress_stage="Preparing video and model",
            )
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
            result = output_service.build_result(
                scores,
                threshold,
                is_anomaly,
                record["duration"],
                time.monotonic() - start_time,
            )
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
            _attach_event_heatmaps(result)
            result["processing_seconds"] = round(time.monotonic() - start_time, 3)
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
