import secrets
from datetime import timedelta

from flask import Flask, g, render_template, request, session
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from backend.config import Config
from backend.routes.responses import api_error
from backend.routes.main_routes import main_routes
from backend.routes.auth_routes import auth_routes
from backend.routes.prediction_routes import prediction_routes
from backend.routes.system_routes import system_routes
from backend.routes.live_routes import live_routes
from backend.routes.video_routes import video_routes
from backend.services import (
    auth_service,
    activity_classification_service,
    anomaly_clip_service,
    camera_service,
    event_classification_service,
    explainability_service,
    incident_report_service,
    inference_service,
    live_monitor_service,
    object_detection_service,
    temporal_localization_service,
    video_service,
)
from backend.services import model_service
from backend.utils.logger import configure_logging
from backend.utils.auth import csrf_request_is_valid, csrf_token


def create_app(config_object=Config):
    logger = configure_logging()
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config.from_object(config_object)
    if isinstance(config_object, dict):
        app.config.update(config_object)
    environment = app.config.get("ENVIRONMENT", "development")
    app.config.setdefault("ENVIRONMENT", environment)
    if environment == "production" and not app.config.get("SECRET_KEY"):
        raise RuntimeError("FLASK_SECRET_KEY must be configured in production")
    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = secrets.token_urlsafe(48)
    app.config.setdefault("SESSION_COOKIE_SECURE", environment == "production")
    app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
    app.config.setdefault("SESSION_COOKIE_SAMESITE", "Strict")
    if environment == "production":
        app.config["SESSION_COOKIE_SECURE"] = True
    app.config.setdefault("PERMANENT_SESSION_LIFETIME_SECONDS", 28800)
    app.config.setdefault("AUTH_REGISTER_MAX_ATTEMPTS", 5)
    app.config.setdefault("AUTH_REGISTER_WINDOW_SECONDS", 3600)
    app.config.setdefault("AUTH_LOGIN_IP_MAX_ATTEMPTS", 20)
    app.config.setdefault("AUTH_LOGIN_IP_WINDOW_SECONDS", 900)
    app.config.setdefault("AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS", 10)
    app.config.setdefault("AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS", 900)
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(
        seconds=app.config["PERMANENT_SESSION_LIFETIME_SECONDS"]
    )
    app.config.setdefault("INFERENCE_RUNNER", inference_service.run_inference)
    app.config.setdefault("MODEL_LOADER", model_service.get_models)
    app.config.setdefault(
        "ANOMALY_CLIP_RUNNER",
        anomaly_clip_service.generate_anomaly_clips,
    )
    app.config.setdefault(
        "EXPLAINABILITY_RUNNER",
        explainability_service.create_explainability_artifacts,
    )
    app.config.setdefault(
        "OBJECT_DETECTION_RUNNER",
        object_detection_service.detect_anomaly_frames,
    )
    app.config.setdefault(
        "OBJECT_VIDEO_ANNOTATOR",
        object_detection_service.annotate_video,
    )
    app.config.setdefault(
        "ACTIVITY_CLASSIFICATION_RUNNER",
        activity_classification_service.classify_activity,
    )
    app.config.setdefault(
        "EVENT_CLASSIFICATION_RUNNER",
        event_classification_service.classify_event,
    )
    app.config.setdefault(
        "TEMPORAL_LOCALIZATION_RUNNER",
        temporal_localization_service.localize_anomalies,
    )
    app.config.setdefault(
        "EVIDENCE_EXTRACTION_RUNNER",
        temporal_localization_service.extract_evidence_frames,
    )
    app.config.setdefault(
        "INCIDENT_EXPLANATION_BUILDER",
        temporal_localization_service.build_incident_explanations,
    )
    app.config.setdefault(
        "INCIDENT_REPORT_BUILDER",
        incident_report_service.build_incident_report,
    )
    app.config.setdefault(
        "INCIDENT_REPORT_WRITER",
        incident_report_service.write_incident_report,
    )
    auth_service.initialize_auth_database(app)
    video_service.initialize_database(app)
    camera_service.initialize_camera_database(app)
    app.extensions["live_monitor_manager"] = live_monitor_service.LiveMonitorManager(app)

    app.register_blueprint(main_routes)
    app.register_blueprint(auth_routes)
    app.register_blueprint(video_routes)
    app.register_blueprint(prediction_routes)
    app.register_blueprint(system_routes)
    app.register_blueprint(live_routes)

    @app.context_processor
    def provide_auth_context():
        return {
            "current_user": getattr(g, "current_user", None),
            "csrf_token": csrf_token,
        }

    @app.before_request
    def authenticate_and_protect_request():
        from flask import redirect, url_for

        if (
            request.endpoint in {"auth.login", "auth.register"}
            and request.content_length is not None
            and request.content_length > 16 * 1024
        ):
            return render_template(
                "error.html",
                message="The authentication request is too large.",
            ), 413

        g.current_user = None
        user_id = session.get("user_id")
        expired_session = bool(user_id)
        if user_id:
            g.current_user = auth_service.get_user_by_id(
                user_id,
                session_version=session.get("auth_version"),
            )
            if g.current_user is None:
                session.clear()

        public_endpoints = {
            "auth.login",
            "auth.register",
            "main.index",
            "main.about",
            "system_api.health",
            "static",
        }
        if request.endpoint not in public_endpoints and g.current_user is None:
            if request.path.startswith("/api/"):
                return api_error(
                    "authentication_required",
                    "Sign in to access this resource.",
                    401,
                )
            return redirect(
                url_for(
                    "auth.login",
                    expired="1" if expired_session else None,
                )
            )

        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if not csrf_request_is_valid():
                if request.path.startswith("/api/"):
                    return api_error(
                        "csrf_failed",
                        "The request could not be verified. Refresh and try again.",
                        400,
                    )
                return render_template(
                    "error.html",
                    message="The request could not be verified. Refresh and try again.",
                ), 400
        return None

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Referrer-Policy",
            "strict-origin-when-cross-origin",
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        if app.config["ENVIRONMENT"] == "production":
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000",
            )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; "
            "media-src 'self' blob:; "
            "connect-src 'self'; "
            "font-src 'self' data:; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'",
        )
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "private, no-store"
            response.vary.add("Cookie")
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_upload(_error):
        if request.path.startswith("/api/"):
            return api_error(
                "file_too_large",
                "Upload exceeds the configured size limit",
                413,
            )
        return render_template("error.html", message="The uploaded file is too large"), 413

    @app.errorhandler(404)
    def handle_not_found(_error):
        if request.path.startswith("/api/"):
            return api_error("not_found", "Resource not found", 404)
        return render_template("404.html"), 404

    @app.errorhandler(Exception)
    def handle_unexpected_error(error):
        if isinstance(error, HTTPException):
            if request.path.startswith("/api/"):
                code = "method_not_allowed" if error.code == 405 else "request_error"
                return api_error(code, error.name, error.code or 500)
            return error
        logger.exception("Unhandled request error")
        if request.path.startswith("/api/"):
            return api_error(
                "internal_error",
                "An unexpected server error occurred",
                500,
            )
        return render_template("error.html", message="An unexpected server error occurred"), 500

    return app


app = create_app()
