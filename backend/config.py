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
    TEMPORAL_LOCALIZATION_MERGE_TOLERANCE_SECONDS = float(
        os.environ.get("TEMPORAL_LOCALIZATION_MERGE_TOLERANCE_SECONDS", "0.5")
    )
    TEMPORAL_LOCALIZATION_MINIMUM_DURATION_SECONDS = float(
        os.environ.get("TEMPORAL_LOCALIZATION_MINIMUM_DURATION_SECONDS", "0")
    )
    TEMPORAL_EVIDENCE_MAX_FRAMES = int(
        os.environ.get("TEMPORAL_EVIDENCE_MAX_FRAMES", "12")
    )
    TEMPORAL_EVIDENCE_JPEG_QUALITY = int(
        os.environ.get("TEMPORAL_EVIDENCE_JPEG_QUALITY", "88")
    )
    DATABASE_PATH = os.environ.get("VIDEO_DATABASE_PATH", str(STORAGE_ROOT / "history.sqlite3"))
    ENVIRONMENT = os.environ.get("APP_ENV", "development").strip().lower()
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SECURE = _environment_flag(
        "SESSION_COOKIE_SECURE",
        default=ENVIRONMENT == "production",
    )
    SESSION_COOKIE_SAMESITE = "Strict"
    PERMANENT_SESSION_LIFETIME_SECONDS = int(
        os.environ.get("SESSION_LIFETIME_SECONDS", "28800")
    )
    AUTH_REGISTER_MAX_ATTEMPTS = int(
        os.environ.get("AUTH_REGISTER_MAX_ATTEMPTS", "5")
    )
    AUTH_REGISTER_WINDOW_SECONDS = int(
        os.environ.get("AUTH_REGISTER_WINDOW_SECONDS", "3600")
    )
    AUTH_LOGIN_IP_MAX_ATTEMPTS = int(
        os.environ.get("AUTH_LOGIN_IP_MAX_ATTEMPTS", "20")
    )
    AUTH_LOGIN_IP_WINDOW_SECONDS = int(
        os.environ.get("AUTH_LOGIN_IP_WINDOW_SECONDS", "900")
    )
    AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS = int(
        os.environ.get("AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS", "10")
    )
    AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS = int(
        os.environ.get("AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS", "900")
    )
    CAMERA_CREDENTIALS_KEY = os.environ.get("CAMERA_CREDENTIALS_KEY")
    CAMERA_ALLOWED_IPS = os.environ.get("CAMERA_ALLOWED_IPS", "")
    CAMERA_ALLOWED_PORTS = os.environ.get(
        "CAMERA_ALLOWED_PORTS",
        "80,443,322,554,8554",
    )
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
    C3D_WEIGHTS_PATH = os.environ.get(
        "C3D_WEIGHTS_PATH",
        str(PROJECT_ROOT / "c3d.pickle"),
    )
    DETECTOR_WEIGHTS_PATH = os.environ.get(
        "ANOMALY_DETECTOR_PATH",
        str(PROJECT_ROOT / "exps" / "models" / "epoch_80000.pt"),
    )
    OBJECT_DETECTION_WEIGHTS_PATH = os.environ.get(
        "OBJECT_DETECTION_WEIGHTS_PATH",
        str(
            PROJECT_ROOT
            / "models"
            / "object_detection"
            / "ssdlite320_mobilenet_v3_large_coco.pth"
        ),
    )
    OBJECT_DETECTION_CONFIDENCE_THRESHOLD = float(
        os.environ.get("OBJECT_DETECTION_CONFIDENCE_THRESHOLD", "0.5")
    )
    OBJECT_DETECTION_IOU_THRESHOLD = float(
        os.environ.get("OBJECT_DETECTION_IOU_THRESHOLD", "0.5")
    )
    OBJECT_DETECTION_SAMPLE_FPS = float(
        os.environ.get("OBJECT_DETECTION_SAMPLE_FPS", "1")
    )
    OBJECT_DETECTION_BATCH_SIZE = int(
        os.environ.get("OBJECT_DETECTION_BATCH_SIZE", "2")
    )
    ACTIVITY_CLASSIFIER_WEIGHTS_PATH = os.environ.get(
        "ACTIVITY_CLASSIFIER_WEIGHTS_PATH",
        str(PROJECT_ROOT / "models" / "activity" / "mc3_18_kinetics400.pth"),
    )
    ACTIVITY_CLASSIFIER_MIN_CONFIDENCE = float(
        os.environ.get("ACTIVITY_CLASSIFIER_MIN_CONFIDENCE", "0.5")
    )
    EVENT_CLASSIFIER_CHECKPOINT_PATH = os.environ.get(
        "EVENT_CLASSIFIER_CHECKPOINT_PATH",
        str(
            PROJECT_ROOT
            / "models"
            / "event_classifier"
            / "event_classifier.pt"
        ),
    )
    EVENT_CLASSIFIER_INIT_WEIGHTS_PATH = os.environ.get(
        "EVENT_CLASSIFIER_INIT_WEIGHTS_PATH",
        str(PROJECT_ROOT / "models" / "activity" / "mc3_18_kinetics400.pth"),
    )
    EVENT_CLASSIFIER_EXPERIMENTS_DIR = os.environ.get(
        "EVENT_CLASSIFIER_EXPERIMENTS_DIR",
        str(PROJECT_ROOT / "models" / "event_classifier" / "experiments"),
    )
    EVENT_CLASSIFIER_BATCH_SIZE = int(
        os.environ.get("EVENT_CLASSIFIER_BATCH_SIZE", "1")
    )
    EVENT_CLASSIFIER_EPOCHS = int(os.environ.get("EVENT_CLASSIFIER_EPOCHS", "20"))
    EVENT_CLASSIFIER_LEARNING_RATE = float(
        os.environ.get("EVENT_CLASSIFIER_LEARNING_RATE", "0.0001")
    )
    EVENT_CLASSIFIER_CLIP_FRAMES = int(
        os.environ.get("EVENT_CLASSIFIER_CLIP_FRAMES", "16")
    )
    EVENT_CLASSIFIER_RESOLUTION = int(
        os.environ.get("EVENT_CLASSIFIER_RESOLUTION", "112")
    )
    EVENT_CLASSIFIER_UNFREEZE_LAYERS = os.environ.get(
        "EVENT_CLASSIFIER_UNFREEZE_LAYERS",
        "layer4",
    )
    EVENT_CLASSIFIER_DEVICE = os.environ.get("EVENT_CLASSIFIER_DEVICE", "auto")
    EVENT_CLASSIFIER_MIXED_PRECISION = os.environ.get(
        "EVENT_CLASSIFIER_MIXED_PRECISION",
        "auto",
    )
    EVENT_CLASSIFIER_EARLY_STOPPING_PATIENCE = int(
        os.environ.get("EVENT_CLASSIFIER_EARLY_STOPPING_PATIENCE", "5")
    )
    EVENT_CLASSIFIER_SCHEDULER_PATIENCE = int(
        os.environ.get("EVENT_CLASSIFIER_SCHEDULER_PATIENCE", "2")
    )
    EVENT_CLASSIFIER_MIN_CONFIDENCE = float(
        os.environ.get("EVENT_CLASSIFIER_MIN_CONFIDENCE", "0.65")
    )
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
    JSON_SORT_KEYS = False
