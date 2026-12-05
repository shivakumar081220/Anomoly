import os
import shutil
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify

from backend.services import model_service


system_routes = Blueprint("system_api", __name__, url_prefix="/api")


@system_routes.get("/health")
def health():
    return jsonify(
        {
            "success": True,
            "data": {
                "status": "ok",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        }
    )


@system_routes.get("/system/status")
def system_status():
    models = model_service.get_model_status(current_app.config)
    return jsonify(
        {
            "success": True,
            "data": {
                "models": models,
                "ffmpeg_available": _ffmpeg_available(),
            },
        }
    )


def _ffmpeg_available():
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return os.path.isfile(system_ffmpeg)
    try:
        import imageio_ffmpeg

        return os.path.isfile(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, OSError, RuntimeError):
        return False
