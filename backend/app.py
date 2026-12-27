import logging
import secrets

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from backend.config import Config
from backend.routes.main_routes import main_routes
from backend.routes.prediction_routes import prediction_routes
from backend.routes.system_routes import system_routes
from backend.routes.live_routes import live_routes
from backend.routes.video_routes import video_routes
from backend.routes.auth_routes import auth_routes
from backend.services import (
    anomaly_clip_service,
    camera_service,
    explainability_service,
    inference_service,
    live_monitor_service,
    video_service,
)
from backend.services import model_service
from backend.utils.logger import configure_logging
from backend.services.auth_service import initialize_auth_database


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
    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = secrets.token_hex(32)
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
    video_service.initialize_database(app)
    camera_service.initialize_camera_database(app)
    initialize_auth_database(app)
    app.extensions["live_monitor_manager"] = live_monitor_service.LiveMonitorManager(app)

    app.register_blueprint(main_routes)
    app.register_blueprint(auth_routes)
    app.register_blueprint(video_routes)
    app.register_blueprint(prediction_routes)
    app.register_blueprint(system_routes)
    app.register_blueprint(live_routes)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_upload(_error):
        if request.path.startswith("/api/"):
            return jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "file_too_large",
                        "message": "Upload exceeds the configured size limit",
                    },
                }
            ), 413
        return render_template("error.html", message="The uploaded file is too large"), 413

    @app.errorhandler(404)
    def handle_not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify(
                {
                    "success": False,
                    "error": {"code": "not_found", "message": "Resource not found"},
                }
            ), 404
        return render_template("404.html"), 404

    @app.errorhandler(Exception)
    def handle_unexpected_error(error):
        if isinstance(error, HTTPException):
            if request.path.startswith("/api/"):
                return jsonify(
                    {
                        "success": False,
                        "error": {
                            "code": "method_not_allowed" if error.code == 405 else "request_error",
                            "message": error.name,
                        },
                    }
                ), error.code
            return error
        logger.exception("Unhandled request error")
        if request.path.startswith("/api/"):
            return jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "internal_error",
                        "message": "An unexpected server error occurred",
                    },
                }
            ), 500
        return render_template("error.html", message="An unexpected server error occurred"), 500

    return app


app = create_app()
