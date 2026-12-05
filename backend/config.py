import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_ROOT = Path(os.environ.get("VIDEO_STORAGE_DIR", PROJECT_ROOT / "storage")).resolve()
MAX_VIDEO_SIZE_BYTES = 200 * 1024 * 1024


def _environment_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    MAX_CONTENT_LENGTH = MAX_VIDEO_SIZE_BYTES + 1024 * 1024
    MAX_VIDEO_SIZE_BYTES = MAX_VIDEO_SIZE_BYTES
    STORAGE_DIR = str(STORAGE_ROOT)
    UPLOAD_DIR = str(STORAGE_ROOT / "uploads")
    PROCESSED_DIR = str(STORAGE_ROOT / "processed")
    CLIPS_DIR = str(STORAGE_ROOT / "clips")
    TEMP_DIR = str(STORAGE_ROOT / "temp")
    ANOMALY_CLIP_MERGE_TOLERANCE_SECONDS = float(
        os.environ.get("ANOMALY_CLIP_MERGE_TOLERANCE_SECONDS", "0.5")
    )
    ANOMALY_CLIP_MINIMUM_DURATION_SECONDS = float(
        os.environ.get("ANOMALY_CLIP_MINIMUM_DURATION_SECONDS", "1.0")
    )
    ANOMALY_CLIP_PADDING_SECONDS = float(
        os.environ.get("ANOMALY_CLIP_PADDING_SECONDS", "3.0")
    )
    ANOMALY_CLIP_VIDEO_CRF = int(os.environ.get("ANOMALY_CLIP_VIDEO_CRF", "18"))
    DATABASE_PATH = os.environ.get("VIDEO_DATABASE_PATH", str(STORAGE_ROOT / "history.sqlite3"))
    CAMERA_CREDENTIALS_KEY = os.environ.get("CAMERA_CREDENTIALS_KEY")
    CAMERA_API_KEY = os.environ.get("CAMERA_API_KEY")
    MAX_CONCURRENT_CAMERAS = int(os.environ.get("MAX_CONCURRENT_CAMERAS", "2"))
    LIVE_DEFAULT_SAMPLING_FPS = float(os.environ.get("LIVE_DEFAULT_SAMPLING_FPS", "2"))
    LIVE_DEFAULT_THRESHOLD = float(os.environ.get("LIVE_DEFAULT_THRESHOLD", "0.05"))
    LIVE_FEATURE_WINDOW = int(os.environ.get("LIVE_FEATURE_WINDOW", "8"))
    LIVE_SCORE_SMOOTHING_WINDOW = int(
        os.environ.get("LIVE_SCORE_SMOOTHING_WINDOW", "3")
    )
    LIVE_ALERT_PERSISTENCE = int(os.environ.get("LIVE_ALERT_PERSISTENCE", "3"))
    LIVE_ALERT_COOLDOWN_SECONDS = float(
        os.environ.get("LIVE_ALERT_COOLDOWN_SECONDS", "30")
    )
    LIVE_PRE_EVENT_SECONDS = float(os.environ.get("LIVE_PRE_EVENT_SECONDS", "3"))
    LIVE_POST_EVENT_SECONDS = float(os.environ.get("LIVE_POST_EVENT_SECONDS", "3"))
    LIVE_RECORDING_FPS = float(os.environ.get("LIVE_RECORDING_FPS", "10"))
    LIVE_PREVIEW_FPS = float(os.environ.get("LIVE_PREVIEW_FPS", "5"))
    LIVE_CONTINUOUS_MAX_SEGMENTS = int(
        os.environ.get("LIVE_CONTINUOUS_MAX_SEGMENTS", "12")
    )
    LIVE_CONTINUOUS_SEGMENT_SECONDS = float(
        os.environ.get("LIVE_CONTINUOUS_SEGMENT_SECONDS", "300")
    )
    LIVE_XAI_ENABLED = _environment_flag("LIVE_XAI_ENABLED", default=False)
    LIVE_CAMERA_OPEN_TIMEOUT_MS = int(
        os.environ.get("LIVE_CAMERA_OPEN_TIMEOUT_MS", "5000")
    )
    LIVE_CAMERA_READ_TIMEOUT_MS = int(
        os.environ.get("LIVE_CAMERA_READ_TIMEOUT_MS", "3000")
    )
    LIVE_STREAM_MAX_WIDTH = int(os.environ.get("LIVE_STREAM_MAX_WIDTH", "640"))
    LIVE_STREAM_MAX_HEIGHT = int(os.environ.get("LIVE_STREAM_MAX_HEIGHT", "360"))
    STREAMLIT_BACKEND_URL = os.environ.get(
        "ANOMOLOY_BACKEND_URL",
        "http://127.0.0.1:5000",
    ).rstrip("/")
    C3D_WEIGHTS_PATH = os.environ.get(
        "C3D_WEIGHTS_PATH",
        str(PROJECT_ROOT / "c3d.pickle"),
    )
    DETECTOR_WEIGHTS_PATH = os.environ.get(
        "ANOMALY_DETECTOR_PATH",
        str(PROJECT_ROOT / "exps" / "models" / "epoch_80000.pt"),
    )
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
    JSON_SORT_KEYS = False
