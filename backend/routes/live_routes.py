import logging
import os
from datetime import datetime, timezone

from flask import (
    Blueprint,
    Response,
    current_app,
    g,
    jsonify,
    request,
    send_file,
    stream_with_context,
)

from backend.routes.responses import api_error as _error
from backend.services import camera_service, live_monitor_service
from backend.utils.file_utils import resolve_storage_path
from backend.utils.validation import validate_job_id


live_routes = Blueprint("live_monitoring_api", __name__, url_prefix="/api")
logger = logging.getLogger(__name__)
_EVENT_SEVERITIES = {"low", "medium", "high"}
_EVENT_STATUSES = {"active", "closed", "interrupted"}


@live_routes.get("/cameras")
def list_cameras():
    manager = _manager()
    cameras = camera_service.list_cameras(
        current_app,
        owner_id=g.current_user["id"],
    )
    data = []
    for camera in cameras:
        item = camera_service.public_camera(camera)
        item["monitoring"] = manager.get_status(camera["id"])
        data.append(item)
    return jsonify(
        {
            "success": True,
            "data": {
                "cameras": data,
                "max_concurrent_cameras": manager.max_concurrent_cameras,
            },
        }
    )


@live_routes.post("/cameras")
def create_camera():
    payload = request.get_json(silent=True)
    try:
        camera = camera_service.create_camera(
            payload,
            current_app,
            owner_id=g.current_user["id"],
        )
    except camera_service.CameraConfigurationError as error:
        return _error("invalid_camera", str(error), 400)
    except Exception:
        logger.exception("Could not save camera configuration")
        return _error("camera_save_failed", "The camera could not be saved", 500)
    return jsonify(
        {"success": True, "data": camera_service.public_camera(camera)}
    ), 201


@live_routes.get("/cameras/<camera_id>")
def get_camera(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    camera = camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    )
    if camera is None:
        return _error("not_found", "Camera not found", 404)
    data = camera_service.public_camera(camera)
    data["monitoring"] = _manager().get_status(camera_id)
    return jsonify({"success": True, "data": data})


@live_routes.put("/cameras/<camera_id>")
def update_camera(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("invalid_request", "A JSON object is required", 400)
    manager = _manager()
    previous = camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    )
    if previous is None:
        return _error("not_found", "Camera not found", 404)
    previous_status = manager.get_status(camera_id)
    was_running = previous_status["connection_status"] in (
        "starting",
        "running",
        "reconnecting",
    )
    if was_running:
        try:
            manager.stop_camera(camera_id)
        except live_monitor_service.LiveMonitoringError as error:
            return _error("camera_stop_failed", str(error), 409)
    try:
        camera = camera_service.update_camera(
            camera_id,
            payload,
            current_app,
            owner_id=g.current_user["id"],
        )
    except camera_service.CameraConfigurationError as error:
        if was_running and previous["enabled"]:
            manager.start_camera(camera_id)
        return _error("invalid_camera", str(error), 400)
    if camera is None:
        return _error("not_found", "Camera not found", 404)
    if was_running and camera["enabled"]:
        manager.start_camera(camera_id)
    data = camera_service.public_camera(camera)
    data["monitoring"] = manager.get_status(camera_id)
    return jsonify({"success": True, "data": data})


@live_routes.delete("/cameras/<camera_id>")
def delete_camera(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    if camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    ) is None:
        return _error("not_found", "Camera not found", 404)
    try:
        deleted = _manager().delete_camera(camera_id)
    except live_monitor_service.LiveMonitoringError as error:
        return _error("camera_stop_failed", str(error), 409)
    if deleted is None:
        return _error("not_found", "Camera not found", 404)
    return jsonify({"success": True, "data": {"camera_id": camera_id}})


@live_routes.post("/cameras/<camera_id>/test")
def test_camera(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    camera = camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    )
    if camera is None:
        return _error("not_found", "Camera not found", 404)
    try:
        result = live_monitor_service.test_camera_connection(
            camera,
            current_app.config,
        )
    except camera_service.CameraConfigurationError as error:
        return _error("invalid_camera", str(error), 400)
    return jsonify({"success": True, "data": result})


@live_routes.post("/cameras/<camera_id>/start")
def start_camera(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    if camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    ) is None:
        return _error("not_found", "Camera not found", 404)
    try:
        status = _manager().start_camera(camera_id)
    except LookupError:
        return _error("not_found", "Camera not found", 404)
    except camera_service.CameraConfigurationError as error:
        return _error("invalid_camera", str(error), 400)
    except live_monitor_service.CameraCapacityError as error:
        return _error("camera_capacity_reached", str(error), 409)
    except live_monitor_service.LiveMonitoringError as error:
        return _error("camera_start_failed", str(error), 409)
    return jsonify({"success": True, "data": status}), 202


@live_routes.post("/cameras/<camera_id>/stop")
def stop_camera(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    if camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    ) is None:
        return _error("not_found", "Camera not found", 404)
    try:
        status = _manager().stop_camera(camera_id)
    except live_monitor_service.LiveMonitoringError as error:
        return _error("camera_stop_failed", str(error), 409)
    return jsonify({"success": True, "data": status})


@live_routes.get("/live/status")
def live_status():
    snapshot = _manager().dashboard_snapshot(owner_id=g.current_user["id"])
    cameras = []
    for camera in snapshot["cameras"]:
        item = camera_service.public_camera(camera)
        item["monitoring"] = dict(snapshot["statuses"][camera["id"]])
        item["monitoring"]["events_today"] = snapshot["events_by_camera"].get(
            camera["id"],
            0,
        )
        cameras.append(item)
    return jsonify(
        {
            "success": True,
            "data": {
                "cameras": cameras,
                "active_cameras": snapshot["active_cameras"],
                "anomaly_cameras": snapshot["anomaly_cameras"],
                "events_today": snapshot["events_today"],
                "max_concurrent_cameras": snapshot["max_concurrent_cameras"],
            },
        }
    )


@live_routes.get("/live/cameras/<camera_id>/status")
def live_camera_status(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    if camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    ) is None:
        return _error("not_found", "Camera not found", 404)
    status = _manager().get_status(camera_id)
    if status is None:
        return _error("not_found", "Camera not found", 404)
    return jsonify({"success": True, "data": status})


@live_routes.get("/live/cameras/<camera_id>/stream.mjpg")
def live_camera_stream(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    if camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    ) is None:
        return _error("not_found", "Camera not found", 404)
    session = _manager().get_preview(camera_id)
    if session is None:
        return _error("camera_not_running", "Start monitoring before opening the preview", 409)

    def frames():
        sequence = -1
        while not session.stop_event.is_set():
            image, sequence = session.wait_for_preview(sequence, timeout=5.0)
            if image is None:
                if session.status in ("stopped", "failed", "stopping"):
                    break
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(image)).encode("ascii")
                + b"\r\n\r\n"
                + image
                + b"\r\n"
            )

    return Response(
        stream_with_context(frames()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "X-Accel-Buffering": "no",
        },
    )


@live_routes.get("/live/cameras/<camera_id>/events")
def live_camera_events(camera_id):
    camera_id = _validated_id(camera_id)
    if camera_id is None:
        return _error("invalid_camera_id", "Invalid camera identifier", 400)
    if camera_service.get_camera(
        camera_id,
        current_app,
        owner_id=g.current_user["id"],
    ) is None:
        return _error("not_found", "Camera not found", 404)
    return _event_list(camera_id)


@live_routes.get("/live/events")
def live_events():
    return _event_list(request.args.get("camera_id"))


@live_routes.get("/live/events/<event_id>")
def get_live_event(event_id):
    event_id = _validated_id(event_id)
    if event_id is None:
        return _error("invalid_event_id", "Invalid event identifier", 400)
    event = camera_service.get_live_event(
        event_id,
        current_app,
        owner_id=g.current_user["id"],
    )
    if event is None:
        return _error("not_found", "Event not found", 404)
    return jsonify({"success": True, "data": _event_with_urls(event)})


@live_routes.patch("/live/events/<event_id>/review")
def review_live_event(event_id):
    event_id = _validated_id(event_id)
    if event_id is None:
        return _error("invalid_event_id", "Invalid event identifier", 400)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("reviewed"), bool):
        return _error("invalid_request", "reviewed must be a boolean", 400)
    event = camera_service.set_live_event_reviewed(
        event_id,
        payload["reviewed"],
        current_app,
        owner_id=g.current_user["id"],
    )
    if event is None:
        return _error("not_found", "Event not found", 404)
    return jsonify({"success": True, "data": _event_with_urls(event)})


@live_routes.get("/live/events/<event_id>/thumbnail")
def live_event_thumbnail(event_id):
    return _send_live_event_file(event_id, "evidence_relpath", "image/jpeg")


@live_routes.get("/live/events/<event_id>/xai")
def live_event_xai(event_id):
    return _send_live_event_file(event_id, "xai_relpath", "image/jpeg")


@live_routes.get("/live/events/<event_id>/clip")
def live_event_clip(event_id):
    event_id = _validated_id(event_id)
    if event_id is None:
        return _error("invalid_event_id", "Invalid event identifier", 400)
    event = camera_service.get_live_event(
        event_id,
        current_app,
        owner_id=g.current_user["id"],
    )
    if event is None:
        return _error("not_found", "Event not found", 404)
    if not event["clip_relpath"]:
        return _error("not_ready", "No finalized clip is available for this event", 409)
    try:
        path = resolve_storage_path(
            current_app.config["STORAGE_DIR"],
            event["clip_relpath"],
        )
    except ValueError:
        return _error("not_found", "Event clip not found", 404)
    if not os.path.isfile(path):
        return _error("not_found", "Event clip not found", 404)
    return send_file(
        path,
        mimetype="video/mp4",
        as_attachment=request.args.get("download") == "1",
        download_name="live-anomaly-{}.mp4".format(event_id),
        conditional=True,
    )


def _event_list(camera_id=None):
    if camera_id:
        camera_id = _validated_id(camera_id)
        if camera_id is None:
            return _error("invalid_camera_id", "Invalid camera identifier", 400)
        if camera_service.get_camera(
            camera_id,
            current_app,
            owner_id=g.current_user["id"],
        ) is None:
            return _error("not_found", "Camera not found", 404)
    severity = request.args.get("severity")
    if severity and severity not in _EVENT_SEVERITIES:
        return _error("invalid_severity", "severity must be low, medium, or high", 400)
    status = request.args.get("status")
    if status and status not in _EVENT_STATUSES:
        return _error(
            "invalid_event_status",
            "status must be active, closed, or interrupted",
            400,
        )
    reviewed = request.args.get("reviewed")
    if reviewed is not None:
        if reviewed.lower() not in ("true", "false"):
            return _error("invalid_reviewed_filter", "reviewed must be true or false", 400)
        reviewed = reviewed.lower() == "true"
    limit = request.args.get("limit", "100")
    try:
        limit = int(limit)
        start_at = _parse_timestamp(request.args.get("start"))
        end_at = _parse_timestamp(request.args.get("end"))
        if start_at and end_at and start_at > end_at:
            raise ValueError("start must be earlier than end")
        events = camera_service.list_live_events(
            current_app,
            camera_id=camera_id,
            start_at=start_at,
            end_at=end_at,
            status=status,
            severity=severity,
            reviewed=reviewed,
            limit=limit,
            owner_id=g.current_user["id"],
        )
    except ValueError as error:
        return _error("invalid_event_filter", str(error), 400)
    return jsonify(
        {
            "success": True,
            "data": [_event_with_urls(event) for event in events],
        }
    )


def _event_with_urls(event):
    data = camera_service.public_event(event)
    event_id = event["id"]
    if event.get("evidence_relpath"):
        data["thumbnail_url"] = "/api/live/events/{}/thumbnail".format(event_id)
    if event.get("clip_relpath"):
        data["clip_url"] = "/api/live/events/{}/clip".format(event_id)
        data["download_url"] = data["clip_url"] + "?download=1"
    if event.get("xai_relpath"):
        data["xai_url"] = "/api/live/events/{}/xai".format(event_id)
    return data


def _send_live_event_file(event_id, path_field, mimetype):
    event_id = _validated_id(event_id)
    if event_id is None:
        return _error("invalid_event_id", "Invalid event identifier", 400)
    event = camera_service.get_live_event(
        event_id,
        current_app,
        owner_id=g.current_user["id"],
    )
    if event is None:
        return _error("not_found", "Event not found", 404)
    relative_path = event.get(path_field)
    if not relative_path:
        return _error("not_available", "Event evidence is not available", 404)
    try:
        path = resolve_storage_path(
            current_app.config["STORAGE_DIR"],
            relative_path,
        )
    except ValueError:
        return _error("not_found", "Event evidence not found", 404)
    if not os.path.isfile(path):
        return _error("not_found", "Event evidence not found", 404)
    return send_file(path, mimetype=mimetype, conditional=True)


def _manager():
    return current_app.extensions["live_monitor_manager"]


def _validated_id(value):
    try:
        return validate_job_id(value)
    except ValueError:
        return None


def _parse_timestamp(value):
    if value is None or value == "":
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as error:
        raise ValueError("timestamps must use ISO 8601 format") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds")
