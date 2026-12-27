import io
import os
import socket

import qrcode
from flask import Blueprint, abort, current_app, redirect, render_template, request, Response, session, url_for

from backend.services import model_service, video_service
from backend.routes.auth_routes import login_required
from backend.services import browser_live_service


main_routes = Blueprint("main", __name__)


@main_routes.get("/")
def index():
    if "user_id" not in session:
        return render_template("login.html")
    return render_template("index.html")


@main_routes.get("/workspace")
@login_required
def workspace():
    return redirect(url_for("main.index"))


@main_routes.get("/live-detection")
@login_required
def live_detection():
    token = browser_live_service.create_session()
    session["browser_live_token"] = token
    return render_template("live_detection.html", live_token=token)


@main_routes.get("/live-detection/qr/<token>")
@login_required
def live_detection_qr(token):
    address = None
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        address = probe.getsockname()[0]
        probe.close()
    except OSError:
        address = None
    if not address:
        address = request.host.split(":")[0]
    if address.startswith("127.") or address == "0.0.0.0":
        address = "localhost"
    port = os.environ.get("FLASK_HTTPS_PORT", "5443")
    phone_url = "https://{}:{}/phone-live/{}".format(address, port, token)
    image = qrcode.make(phone_url)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return Response(output.getvalue(), mimetype="image/png")


@main_routes.get("/phone-live/<token>")
def phone_live(token):
    try:
        browser_live_service.status(token)
    except LookupError:
        abort(404)
    return render_template("phone_live.html", live_token=token)


@main_routes.post("/api/live-detection/<token>/frame")
def browser_live_frame(token):
    jpeg = request.files.get("frame")
    if jpeg is None:
        return {"success": False, "error": "Camera frame is required"}, 400
    try:
        result = browser_live_service.add_frame(token, jpeg.read())
        return {"success": True, "data": result}
    except LookupError as error:
        return {"success": False, "error": str(error)}, 404
    except (ValueError, RuntimeError) as error:
        return {"success": False, "error": str(error)}, 400


@main_routes.get("/api/live-detection/<token>/status")
def browser_live_status(token):
    try:
        return {"success": True, "data": browser_live_service.status(token)}
    except LookupError as error:
        return {"success": False, "error": str(error)}, 404


@main_routes.get("/api/live-detection/<token>/preview")
def browser_live_preview(token):
    try:
        preview = browser_live_service.preview(token)
    except LookupError as error:
        return {"success": False, "error": str(error)}, 404
    if preview is None:
        abort(404)
    return Response(preview, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@main_routes.get("/dashboard")
@login_required
def dashboard():
    return render_template(
        "dashboard.html",
        summary=video_service.dashboard_summary(),
        system=model_service.get_model_status(current_app.config),
    )


@main_routes.get("/analyze")
@login_required
def analyze():
    return render_template("analyze.html")


@main_routes.get("/results/<job_id>")
@login_required
def results(job_id):
    record = video_service.get_analysis(job_id)
    if record is None:
        abort(404)
    return render_template("results.html", job_id=record["id"])


@main_routes.get("/history")
@login_required
def history():
    return render_template("history.html", records=video_service.list_analyses())


@main_routes.get("/live")
@login_required
def live_monitoring():
    return render_template("live.html")


@main_routes.get("/cameras")
@login_required
def camera_management():
    return render_template("cameras.html")


@main_routes.get("/events")
@login_required
def anomaly_events():
    return render_template("events.html")
