from flask import Blueprint, abort, current_app, g, render_template

from backend.services import model_service, video_service


main_routes = Blueprint("main", __name__)


@main_routes.get("/")
def index():
    return render_template("index.html")


@main_routes.get("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        summary=video_service.dashboard_summary(
            owner_id=g.current_user["id"],
        ),
        system=model_service.get_model_status(current_app.config),
    )


@main_routes.get("/analyze")
def analyze():
    return render_template("analyze.html")


@main_routes.get("/results/<job_id>")
def results(job_id):
    record = video_service.get_analysis(
        job_id,
        owner_id=g.current_user["id"],
    )
    if record is None:
        abort(404)
    return render_template("results.html", job_id=record["id"])


@main_routes.get("/history")
def history():
    return render_template(
        "history.html",
        records=video_service.list_analyses(owner_id=g.current_user["id"]),
    )


@main_routes.get("/account")
def account():
    return render_template("account.html")


@main_routes.get("/live")
def live_monitoring():
    return render_template("live.html")


@main_routes.get("/cameras")
def camera_management():
    return render_template("cameras.html")


@main_routes.get("/events")
def anomaly_events():
    return render_template("events.html")


@main_routes.get("/about")
def about():
    return render_template("about.html")
