import uuid

from werkzeug.utils import secure_filename

from backend.inference import SUPPORTED_VIDEO_EXTENSIONS


def validate_job_id(value):
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("Invalid job identifier") from error


def sanitize_upload_filename(filename):
    safe_name = secure_filename(filename or "")
    if not safe_name:
        raise ValueError("Choose a video file with a valid filename")
    extension = "." + safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("Unsupported video format")
    return safe_name
