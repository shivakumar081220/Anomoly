import logging
import os
import re

from flask import Blueprint, current_app, g, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from backend.routes.responses import api_error as _error
from backend.services import explainability_service, video_service
from backend.utils.file_utils import resolve_storage_path
from backend.utils.validation import validate_job_id


video_routes = Blueprint("videos_api", __name__, url_prefix="/api/videos")
logger = logging.getLogger(__name__)


def _serialize_record(record):
    result = {
        "job_id": record["id"],
        "filename": record["filename"],
        "status": record["status"],
        "duration": record["duration"],
        "width": record["width"],
        "height": record["height"],
        "fps": record["fps"],
        "progress_stage": record.get("progress_stage"),
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
    }
    if record["result"]:
        result["anomaly_score"] = record["result"]["anomaly_score"]
        result["result_status"] = record["result"]["status"]
    if record["processing_seconds"] is not None:
        result["processing_seconds"] = record["processing_seconds"]
    if record["error_message"]:
        result["error"] = record["error_message"]
    return result


def _get_record(job_id):
    try:
        normalized_id = validate_job_id(job_id)
    except ValueError:
        return None, _error("invalid_job_id", "Invalid analysis identifier", 400)
    record = video_service.get_analysis(
        normalized_id,
        owner_id=g.current_user["id"],
    )
    if record is None:
        return None, _error("not_found", "Analysis not found", 404)
    return record, None


@video_routes.post("/upload")
def upload_video():
    uploaded_file = request.files.get("file")
    try:
        record = video_service.store_video_upload(
            uploaded_file,
            owner_id=g.current_user["id"],
        )
    except RequestEntityTooLarge:
        return _error("file_too_large", "Upload exceeds the configured size limit", 413)
    except video_service.UploadTooLargeError as error:
        return _error("file_too_large", str(error), 413)
    except ValueError as error:
        message = str(error)
        code = "unsupported_format" if "format" in message.lower() else "invalid_video"
        status = 415 if code == "unsupported_format" else 400
        return _error(code, message, status)
    except Exception:
        logger.exception("Video upload failed")
        return _error("upload_failed", "The video could not be uploaded", 500)

    return jsonify({"success": True, "data": _serialize_record(record)}), 201


@video_routes.get("/history")
def history():
    records = video_service.list_analyses(owner_id=g.current_user["id"])
    return jsonify(
        {"success": True, "data": [_serialize_record(record) for record in records]}
    )


@video_routes.get("/original/<job_id>")
def original_video(job_id):
    return _send_video(job_id, "original_relpath", as_attachment=False)


@video_routes.get("/processed/<job_id>")
def processed_video(job_id):
    return _send_video(
        job_id,
        "processed_relpath",
        as_attachment=request.args.get("download") == "1",
    )


@video_routes.get("/report/<job_id>")
def incident_report_download(job_id):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    if record["status"] != "completed":
        return _error("not_ready", "The incident report is not ready", 409)
    report = (record["result"] or {}).get("incident_report") or {}
    if not report.get("available"):
        return _error("not_available", "The incident report is not available", 404)
    try:
        report_path = resolve_storage_path(
            current_app.config["STORAGE_DIR"],
            video_service.analysis_artifact_relpath(
                record,
                "evidence",
                "incident_report.json",
            ),
        )
    except ValueError:
        return _error("not_found", "Incident report was not found", 404)
    if not os.path.isfile(report_path):
        return _error("not_found", "Incident report was not found", 404)
    return send_file(
        report_path,
        mimetype="application/json",
        as_attachment=True,
        download_name="{}_incident_report.json".format(record["id"]),
        conditional=True,
    )


@video_routes.get("/evidence/<job_id>/<filename>")
def evidence_image(job_id, filename):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    if record["status"] != "completed":
        return _error("not_ready", "Evidence frames are not ready", 409)
    evidence = (record["result"] or {}).get("evidence") or {}
    allowed_filenames = {
        frame.get("filename")
        for frame in evidence.get("frames", [])
        if isinstance(frame, dict)
    }
    if (
        not evidence.get("available")
        or not re.fullmatch(r"evidence-[0-9]{3}\.jpg", filename)
        or filename not in allowed_filenames
    ):
        return _error("not_found", "Evidence image was not found", 404)
    try:
        image_path = resolve_storage_path(
            current_app.config["STORAGE_DIR"],
            video_service.analysis_artifact_relpath(record, "evidence", filename),
        )
    except ValueError:
        return _error("not_found", "Evidence image was not found", 404)
    if not os.path.isfile(image_path):
        return _error("not_found", "Evidence image was not found", 404)
    return send_file(image_path, mimetype="image/jpeg", conditional=True)


@video_routes.get("/clips/<job_id>")
def anomaly_clips(job_id):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    if record["status"] != "completed":
        return _error("not_ready", "Anomaly clips are not ready", 409)
    clips = (record["result"] or {}).get("anomaly_clips")
    if not clips:
        return _error("not_available", "Anomaly clip data is not available", 404)
    return jsonify({"success": True, "data": _add_clip_urls(record, clips)})


@video_routes.get("/clips/<job_id>/archive.zip")
def anomaly_clips_archive(job_id):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    if record["status"] != "completed":
        return _error("not_ready", "Anomaly clip archive is not ready", 409)
    clips = (record["result"] or {}).get("anomaly_clips") or {}
    if not clips.get("available") or not clips.get("archive_available"):
        return _error("not_available", "Anomaly clip archive is not available", 404)
    archive_path = resolve_storage_path(
        current_app.config["STORAGE_DIR"],
        video_service.analysis_artifact_relpath(
            record,
            "clips",
            "anomaly_clips.zip",
        ),
    )
    if not os.path.isfile(archive_path):
        return _error("not_found", "Anomaly clip archive was not found", 404)
    return send_file(
        archive_path,
        mimetype="application/zip",
        as_attachment=True,
        download_name="{}_anomaly_clips.zip".format(record["id"]),
        conditional=True,
    )


@video_routes.get("/clips/<job_id>/<event_id>/thumbnail")
def anomaly_clip_thumbnail(job_id, event_id):
    record, event, error_response = _get_clip_event(job_id, event_id)
    if error_response:
        return error_response
    thumbnail_path = resolve_storage_path(
        current_app.config["STORAGE_DIR"],
        video_service.analysis_artifact_relpath(
            record,
            "clips",
            event["event_id"] + ".jpg",
        ),
    )
    if not os.path.isfile(thumbnail_path):
        return _error("not_found", "Anomaly clip thumbnail was not found", 404)
    return send_file(
        thumbnail_path,
        mimetype="image/jpeg",
        conditional=True,
    )


@video_routes.get("/clips/<job_id>/<event_id>")
def anomaly_clip(job_id, event_id):
    record, event, error_response = _get_clip_event(job_id, event_id)
    if error_response:
        return error_response
    clip_path = resolve_storage_path(
        current_app.config["STORAGE_DIR"],
        video_service.analysis_artifact_relpath(
            record,
            "clips",
            event["event_id"] + ".mp4",
        ),
    )
    if not os.path.isfile(clip_path):
        return _error("not_found", "Anomaly clip was not found", 404)
    return send_file(
        clip_path,
        mimetype="video/mp4",
        as_attachment=request.args.get("download") == "1",
        download_name=event["filename"],
        conditional=True,
    )


@video_routes.get("/timeline/<job_id>")
def frame_timeline(job_id):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    explanation = (record["result"] or {}).get("explainability", {})
    if not explanation.get("available"):
        return _error("not_available", "Frame explainability is not available", 404)

    max_points = request.args.get("max_points")
    try:
        if max_points is not None:
            max_points = int(max_points)
            if max_points <= 0 or max_points > 2000:
                raise ValueError("max_points must be between 1 and 2000")
            timeline_args = {"max_points": max_points}
        else:
            start_frame = int(request.args.get("start_frame", "0"))
            limit = int(request.args.get("limit", "1000"))
            if limit <= 0 or limit > 5000:
                raise ValueError("limit must be between 1 and 5000")
            timeline_args = {"start_frame": start_frame, "limit": limit}
    except ValueError as error:
        return _error("invalid_timeline_range", str(error), 400)

    try:
        output_dir = resolve_storage_path(
            current_app.config["STORAGE_DIR"],
            video_service.analysis_artifact_relpath(record, "explanations"),
        )
        timeline = explainability_service.load_frame_timeline(
            output_dir,
            **timeline_args
        )
    except explainability_service.InvalidTimelineDataError:
        return _error(
            "timeline_unavailable",
            "Frame timeline data is invalid",
            500,
        )
    except FileNotFoundError:
        return _error("not_available", "Frame timeline is not available", 404)
    except ValueError as error:
        return _error("invalid_timeline_range", str(error), 400)

    timeline.update(
        {
            "fps": record["fps"],
            "timestamps_seconds": [
                round(index / record["fps"], 3)
                for index in timeline["frame_indices"]
            ],
            "threshold": record["result"]["threshold"],
            "score_resolution": explanation["score_resolution"],
        }
    )
    return jsonify({"success": True, "data": timeline})


@video_routes.get("/explanations/<job_id>/<filename>")
def explanation_image(job_id, filename):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    explanation = (record["result"] or {}).get("explainability", {})
    if not explanation.get("available") or not re.fullmatch(
        r"segment-(?:0[0-9]|[12][0-9]|3[01])\.jpg",
        filename,
    ):
        return _error("not_found", "Explainability image not found", 404)
    try:
        image_path = resolve_storage_path(
            current_app.config["STORAGE_DIR"],
            video_service.analysis_artifact_relpath(
                record,
                "explanations",
                filename,
            ),
        )
    except ValueError:
        return _error("not_found", "Explainability image not found", 404)
    if not os.path.isfile(image_path):
        return _error("not_found", "Explainability image not found", 404)
    return send_file(image_path, mimetype="image/jpeg", conditional=True)


@video_routes.delete("/<job_id>")
def delete_video(job_id):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    try:
        deleted = video_service.delete_analysis(
            record["id"],
            owner_id=g.current_user["id"],
        )
    except RuntimeError as error:
        return _error("job_active", str(error), 409)
    except (OSError, ValueError):
        logger.exception("Could not remove all files for analysis %s", record["id"])
        return _error(
            "delete_failed",
            "Analysis files could not be removed. Close active downloads and retry.",
            500,
        )
    if deleted is None:
        return _error("not_found", "Analysis not found", 404)
    return jsonify({"success": True, "data": {"job_id": deleted["id"]}})


def _send_video(job_id, path_field, as_attachment):
    record, error_response = _get_record(job_id)
    if error_response:
        return error_response
    relative_path = record[path_field]
    if not relative_path:
        return _error("not_ready", "The requested video is not available", 404)
    if path_field == "processed_relpath" and record["status"] != "completed":
        return _error("not_ready", "The processed video is not ready", 409)
    try:
        path = resolve_storage_path(current_app.config["STORAGE_DIR"], relative_path)
    except ValueError:
        logger.error("Unsafe stored path on analysis %s", record["id"])
        return _error("not_found", "Video not found", 404)
    if not os.path.isfile(path):
        return _error("not_found", "Video not found", 404)
    return send_file(
        path,
        mimetype="video/mp4" if path.lower().endswith(".mp4") else None,
        as_attachment=as_attachment,
        download_name=record["filename"] if as_attachment else None,
        conditional=True,
    )


def _get_clip_event(job_id, event_id):
    record, error_response = _get_record(job_id)
    if error_response:
        return None, None, error_response
    if record["status"] != "completed":
        return None, None, _error("not_ready", "Anomaly clips are not ready", 409)
    if not re.fullmatch(r"anomaly_[0-9]{3,}", event_id):
        return None, None, _error("invalid_clip_id", "Invalid anomaly clip identifier", 400)
    clips = (record["result"] or {}).get("anomaly_clips") or {}
    for event in clips.get("events", []):
        if event.get("event_id") == event_id:
            return record, event, None
    return None, None, _error("not_found", "Anomaly clip was not found", 404)


def _add_clip_urls(record, clips):
    response = dict(clips)
    response["list_url"] = "/api/videos/clips/{}".format(record["id"])
    response["original_url"] = "/api/videos/original/{}".format(record["id"])
    if response.get("archive_available"):
        response["archive_url"] = "/api/videos/clips/{}/archive.zip".format(record["id"])
    response["events"] = []
    for event in clips.get("events", []):
        response_event = dict(event)
        response_event["url"] = "/api/videos/clips/{}/{}".format(
            record["id"],
            event["event_id"],
        )
        response_event["download_url"] = response_event["url"] + "?download=1"
        response_event["thumbnail_url"] = response_event["url"] + "/thumbnail"
        response_event["heatmaps"] = []
        for heatmap in event.get("heatmaps", []):
            response_heatmap = dict(heatmap)
            response_heatmap["url"] = "/api/videos/explanations/{}/{}".format(
                record["id"],
                heatmap["filename"],
            )
            response_event["heatmaps"].append(response_heatmap)
        response["events"].append(response_event)
    return response
