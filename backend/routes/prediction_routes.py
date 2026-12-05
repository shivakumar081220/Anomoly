import logging

from flask import Blueprint, current_app, jsonify, request

from backend.extensions import ANALYSIS_EXECUTOR
from backend.services import inference_service, video_service
from backend.utils.validation import validate_job_id


prediction_routes = Blueprint("predictions_api", __name__, url_prefix="/api/videos")
logger = logging.getLogger(__name__)


@prediction_routes.post("/analyze")
def analyze_video():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return _error("invalid_request", "A JSON object is required", 400)
    try:
        job_id = validate_job_id(payload.get("job_id"))
    except ValueError:
        return _error("invalid_job_id", "A valid job_id is required", 400)
    explainability_requested = payload.get("explainability", False)
    if not isinstance(explainability_requested, bool):
        return _error("invalid_explainability_option", "explainability must be a boolean", 400)

    record = video_service.get_analysis(job_id)
    if record is None:
        return _error("not_found", "Uploaded video not found", 404)
    if not video_service.queue_analysis(job_id):
        return _error("job_already_started", "This video has already been submitted", 409)

    try:
        app = current_app._get_current_object()
        ANALYSIS_EXECUTOR.submit(
            inference_service.process_analysis_job,
            app,
            job_id,
            explainability_requested,
        )
    except Exception:
        logger.exception("Could not submit analysis job %s", job_id)
        video_service.update_analysis(
            job_id,
            status="failed",
            error_message="The analysis could not be started.",
        )
        return _error("queue_failed", "The analysis could not be started", 503)

    return jsonify(
        {"success": True, "data": {"job_id": job_id, "status": "queued"}}
    ), 202


@prediction_routes.get("/status/<job_id>")
def analysis_status(job_id):
    record, error = _find_record(job_id)
    if error:
        return error
    data = {
        "job_id": record["id"],
        "status": record["status"],
        "progress_stage": record.get("progress_stage"),
    }
    if record["error_message"]:
        data["error"] = record["error_message"]
    return jsonify({"success": True, "data": data})


@prediction_routes.get("/result/<job_id>")
def analysis_result(job_id):
    record, error = _find_record(job_id)
    if error:
        return error
    if record["status"] != "completed":
        status_code = 500 if record["status"] == "failed" else 202
        response = {
            "success": False,
            "error": {
                "code": record["status"],
                "message": record["error_message"] or "Analysis is not complete",
            },
        }
        return jsonify(response), status_code

    result = record["result"]
    if result and result.get("explainability", {}).get("available"):
        explanation = result["explainability"]
        explanation["timeline_url"] = (
            "/api/videos/timeline/{}?max_points=1200".format(record["id"])
        )
        for segment in explanation.get("segments", []):
            heatmap = segment.get("heatmap")
            if heatmap:
                heatmap["url"] = "/api/videos/explanations/{}/{}".format(
                    record["id"],
                    heatmap["filename"],
                )
    clips = (result or {}).get("anomaly_clips")
    if clips and clips.get("available"):
        clips["list_url"] = "/api/videos/clips/{}".format(record["id"])
        clips["original_url"] = "/api/videos/original/{}".format(record["id"])
        if clips.get("archive_available"):
            clips["archive_url"] = "/api/videos/clips/{}/archive.zip".format(record["id"])
        for event in clips.get("events", []):
            event["url"] = "/api/videos/clips/{}/{}".format(
                record["id"],
                event["event_id"],
            )
            event["download_url"] = event["url"] + "?download=1"
            event["thumbnail_url"] = event["url"] + "/thumbnail"
            for heatmap in event.get("heatmaps", []):
                heatmap["url"] = "/api/videos/explanations/{}/{}".format(
                    record["id"],
                    heatmap["filename"],
                )

    return jsonify(
        {
            "success": True,
            "data": {
                "job_id": record["id"],
                "filename": record["filename"],
                "video": {
                    "duration": record["duration"],
                    "width": record["width"],
                    "height": record["height"],
                    "fps": record["fps"],
                },
                "result": result,
                "media": {
                    "original": "/api/videos/original/{}".format(record["id"]),
                    "processed": "/api/videos/processed/{}".format(record["id"]),
                    "download": "/api/videos/processed/{}?download=1".format(record["id"]),
                },
            },
        }
    )


def _find_record(job_id):
    try:
        normalized_id = validate_job_id(job_id)
    except ValueError:
        return None, _error("invalid_job_id", "Invalid analysis identifier", 400)
    record = video_service.get_analysis(normalized_id)
    if record is None:
        return None, _error("not_found", "Analysis not found", 404)
    return record, None


def _error(code, message, status):
    return jsonify(
        {"success": False, "error": {"code": code, "message": message}}
    ), status
