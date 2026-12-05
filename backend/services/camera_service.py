import math
import os
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from cryptography.fernet import Fernet, InvalidToken

from backend.utils.file_utils import resolve_storage_path


_CAMERA_FIELDS = (
    "name",
    "source_display",
    "source_value",
    "source_encrypted",
    "username_value",
    "password_value",
    "credentials_encrypted",
    "location",
    "sampling_fps",
    "threshold",
    "alerts_enabled",
    "enabled",
    "recording_mode",
    "pre_event_seconds",
    "post_event_seconds",
    "persistence_frames",
    "cooldown_seconds",
)


class CameraConfigurationError(ValueError):
    pass


def initialize_camera_database(app):
    live_root = os.path.join(app.config["STORAGE_DIR"], "live")
    os.makedirs(os.path.join(live_root, "events"), exist_ok=True)
    os.makedirs(os.path.join(live_root, "recordings"), exist_ok=True)
    with _connect(app) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS cameras (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_display TEXT NOT NULL,
                source_value TEXT NOT NULL,
                source_encrypted INTEGER NOT NULL DEFAULT 0,
                username_value TEXT NOT NULL DEFAULT '',
                password_value TEXT NOT NULL DEFAULT '',
                credentials_encrypted INTEGER NOT NULL DEFAULT 0,
                location TEXT NOT NULL DEFAULT '',
                sampling_fps REAL NOT NULL,
                threshold REAL NOT NULL,
                alerts_enabled INTEGER NOT NULL DEFAULT 1,
                enabled INTEGER NOT NULL DEFAULT 1,
                recording_mode TEXT NOT NULL DEFAULT 'off',
                pre_event_seconds REAL NOT NULL DEFAULT 3,
                post_event_seconds REAL NOT NULL DEFAULT 3,
                persistence_frames INTEGER NOT NULL DEFAULT 3,
                cooldown_seconds REAL NOT NULL DEFAULT 30,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS live_events (
                id TEXT PRIMARY KEY,
                camera_id TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                location TEXT NOT NULL,
                detected_at TEXT NOT NULL,
                start_at TEXT NOT NULL,
                end_at TEXT,
                maximum_score REAL NOT NULL,
                average_score REAL NOT NULL,
                threshold REAL NOT NULL,
                severity TEXT NOT NULL,
                reviewed INTEGER NOT NULL DEFAULT 0,
                evidence_relpath TEXT,
                clip_relpath TEXT,
                xai_relpath TEXT,
                status TEXT NOT NULL DEFAULT 'anomaly',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS live_events_detected_at_idx "
            "ON live_events(detected_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS live_events_camera_idx "
            "ON live_events(camera_id, detected_at)"
        )


@contextmanager
def _connect(app=None):
    if app is None:
        from flask import current_app

        app = current_app
    connection = sqlite3.connect(app.config["DATABASE_PATH"], timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def create_camera(payload, app=None):
    app = _resolve_app(app)
    values = _normalize_camera_values(payload, app)
    camera_id = str(uuid.uuid4())
    now = _now()
    fields = ("id",) + _CAMERA_FIELDS + ("created_at", "updated_at")
    row_values = (camera_id,) + tuple(values[field] for field in _CAMERA_FIELDS) + (now, now)
    placeholders = ", ".join("?" for _ in fields)
    with _connect(app) as connection:
        connection.execute(
            "INSERT INTO cameras ({}) VALUES ({})".format(
                ", ".join(fields),
                placeholders,
            ),
            row_values,
        )
    return get_camera(camera_id, app)


def update_camera(camera_id, payload, app=None):
    app = _resolve_app(app)
    previous = get_camera(camera_id, app)
    if previous is None:
        return None
    values = _normalize_camera_values(payload, app, previous=previous)
    assignments = ", ".join("{} = ?".format(field) for field in _CAMERA_FIELDS)
    with _connect(app) as connection:
        cursor = connection.execute(
            "UPDATE cameras SET {}, updated_at = ? WHERE id = ?".format(assignments),
            tuple(values[field] for field in _CAMERA_FIELDS) + (_now(), camera_id),
        )
    if cursor.rowcount != 1:
        return None
    return get_camera(camera_id, app)


def get_camera(camera_id, app=None):
    app = _resolve_app(app)
    with _connect(app) as connection:
        row = connection.execute(
            "SELECT * FROM cameras WHERE id = ?",
            (camera_id,),
        ).fetchone()
    return _decode_camera(row, app)


def list_cameras(app=None):
    app = _resolve_app(app)
    with _connect(app) as connection:
        rows = connection.execute(
            "SELECT * FROM cameras ORDER BY name COLLATE NOCASE, id"
        ).fetchall()
    return [_decode_camera(row, app) for row in rows]


def delete_camera(camera_id, app=None):
    app = _resolve_app(app)
    camera = get_camera(camera_id, app)
    if camera is None:
        return None
    with _connect(app) as connection:
        connection.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
    camera_root = resolve_storage_path(
        app.config["STORAGE_DIR"],
        "live/cameras/{}".format(camera_id),
    )
    if os.path.isdir(camera_root):
        shutil.rmtree(camera_root)
    for relative_path in (
        "live/events/{}".format(camera_id),
        "live/recordings/{}".format(camera_id),
    ):
        path = resolve_storage_path(app.config["STORAGE_DIR"], relative_path)
        if os.path.isdir(path):
            shutil.rmtree(path)
    return camera


def create_live_event(camera, values, app=None, event_id=None):
    app = _resolve_app(app)
    event_id = event_id or str(uuid.uuid4())
    now = _now()
    fields = (
        "id",
        "camera_id",
        "camera_name",
        "location",
        "detected_at",
        "start_at",
        "end_at",
        "maximum_score",
        "average_score",
        "threshold",
        "severity",
        "reviewed",
        "evidence_relpath",
        "clip_relpath",
        "xai_relpath",
        "status",
        "created_at",
        "updated_at",
    )
    row_values = (
        event_id,
        camera["id"],
        camera["name"],
        camera.get("location", ""),
        values["detected_at"],
        values["start_at"],
        values.get("end_at"),
        float(values["maximum_score"]),
        float(values["average_score"]),
        float(values["threshold"]),
        values["severity"],
        0,
        values.get("evidence_relpath"),
        values.get("clip_relpath"),
        values.get("xai_relpath"),
        values.get("status", "anomaly"),
        now,
        now,
    )
    with _connect(app) as connection:
        connection.execute(
            "INSERT INTO live_events ({}) VALUES ({})".format(
                ", ".join(fields),
                ", ".join("?" for _ in fields),
            ),
            row_values,
        )
    return get_live_event(event_id, app)


def update_live_event(event_id, app=None, **values):
    app = _resolve_app(app)
    allowed = {
        "end_at",
        "maximum_score",
        "average_score",
        "severity",
        "evidence_relpath",
        "clip_relpath",
        "xai_relpath",
        "status",
    }
    if set(values) - allowed:
        raise ValueError("Unsupported live-event update field")
    if not values:
        return get_live_event(event_id, app)
    values["updated_at"] = _now()
    assignments = ", ".join("{} = ?".format(field) for field in values)
    with _connect(app) as connection:
        cursor = connection.execute(
            "UPDATE live_events SET {} WHERE id = ?".format(assignments),
            tuple(values.values()) + (event_id,),
        )
    if cursor.rowcount != 1:
        return None
    return get_live_event(event_id, app)


def get_live_event(event_id, app=None):
    app = _resolve_app(app)
    with _connect(app) as connection:
        row = connection.execute(
            "SELECT * FROM live_events WHERE id = ?",
            (event_id,),
        ).fetchone()
    return _decode_event(row)


def list_live_events(
    app=None,
    camera_id=None,
    start_at=None,
    end_at=None,
    status=None,
    severity=None,
    reviewed=None,
    limit=100,
):
    app = _resolve_app(app)
    if not isinstance(limit, int) or limit < 1 or limit > 500:
        raise ValueError("Event limit must be between 1 and 500")
    clauses = []
    parameters = []
    if camera_id:
        clauses.append("camera_id = ?")
        parameters.append(camera_id)
    if start_at:
        clauses.append("detected_at >= ?")
        parameters.append(start_at)
    if end_at:
        clauses.append("detected_at <= ?")
        parameters.append(end_at)
    if status:
        clauses.append("status = ?")
        parameters.append(status)
    if severity:
        clauses.append("severity = ?")
        parameters.append(severity)
    if reviewed is not None:
        clauses.append("reviewed = ?")
        parameters.append(1 if reviewed else 0)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with _connect(app) as connection:
        rows = connection.execute(
            "SELECT * FROM live_events{} ORDER BY detected_at DESC LIMIT ?".format(where),
            tuple(parameters + [limit]),
        ).fetchall()
    return [_decode_event(row) for row in rows]


def set_live_event_reviewed(event_id, reviewed, app=None):
    if not isinstance(reviewed, bool):
        raise ValueError("reviewed must be a boolean")
    app = _resolve_app(app)
    with _connect(app) as connection:
        cursor = connection.execute(
            "UPDATE live_events SET reviewed = ?, updated_at = ? WHERE id = ?",
            (1 if reviewed else 0, _now(), event_id),
        )
    return get_live_event(event_id, app) if cursor.rowcount else None


def live_event_summary(app=None):
    app = _resolve_app(app)
    today = datetime.now(timezone.utc).date().isoformat()
    with _connect(app) as connection:
        active_cameras = connection.execute(
            "SELECT COUNT(*) FROM cameras WHERE enabled = 1"
        ).fetchone()[0]
        events_today = connection.execute(
            "SELECT COUNT(*) FROM live_events WHERE detected_at >= ?",
            (today,),
        ).fetchone()[0]
        camera_rows = connection.execute(
            """
            SELECT camera_id, COUNT(*) AS event_count
            FROM live_events
            WHERE detected_at >= ?
            GROUP BY camera_id
            """,
            (today,),
        ).fetchall()
    return {
        "configured_cameras": active_cameras,
        "events_today": events_today,
        "events_by_camera": {
            row["camera_id"]: row["event_count"]
            for row in camera_rows
        },
    }


def public_camera(camera):
    if camera is None:
        return None
    return {
        "id": camera["id"],
        "name": camera["name"],
        "location": camera["location"],
        "source_display": camera["source_display"],
        "has_credentials": bool(camera.get("username") or camera.get("password")),
        "sampling_fps": camera["sampling_fps"],
        "threshold": camera["threshold"],
        "alerts_enabled": bool(camera["alerts_enabled"]),
        "enabled": bool(camera["enabled"]),
        "recording_mode": camera["recording_mode"],
        "pre_event_seconds": camera["pre_event_seconds"],
        "post_event_seconds": camera["post_event_seconds"],
        "persistence_frames": camera["persistence_frames"],
        "cooldown_seconds": camera["cooldown_seconds"],
        "created_at": camera["created_at"],
        "updated_at": camera["updated_at"],
    }


def public_event(event):
    if event is None:
        return None
    return {
        "id": event["id"],
        "camera_id": event["camera_id"],
        "camera_name": event["camera_name"],
        "location": event["location"],
        "detected_at": event["detected_at"],
        "start_at": event["start_at"],
        "end_at": event["end_at"],
        "maximum_score": event["maximum_score"],
        "average_score": event["average_score"],
        "threshold": event["threshold"],
        "severity": event["severity"],
        "reviewed": bool(event["reviewed"]),
        "status": event["status"],
        "has_evidence": bool(event["evidence_relpath"]),
        "has_clip": bool(event["clip_relpath"]),
        "has_xai": bool(event["xai_relpath"]),
        "created_at": event["created_at"],
        "updated_at": event["updated_at"],
    }


def severity_for_score(score, threshold):
    ratio = float(score) / max(float(threshold), 1e-6)
    if ratio >= 2.0:
        return "high"
    if ratio >= 1.25:
        return "medium"
    return "low"


def _normalize_camera_values(payload, app, previous=None):
    if not isinstance(payload, dict):
        raise CameraConfigurationError("A JSON object is required")
    source_was_supplied = payload.get("source") not in (None, "")
    source_value = payload.get("source")
    if source_value in (None, "") and previous:
        source_value = previous["source"]
    source, source_display, embedded_username, embedded_password, source_needs_encryption = (
        _normalize_source(source_value)
    )
    same_previous_source = False
    if previous:
        previous_source = _normalize_source(previous["source"])[0]
        same_previous_source = source == previous_source
    username = payload.get("username")
    password = payload.get("password")
    clear_credentials = _boolean(
        payload.get("clear_credentials", False),
        "clear_credentials",
    )
    if previous and not clear_credentials and (
        not source_was_supplied or same_previous_source
    ):
        username = username or previous.get("username", "")
        password = password or previous.get("password", "")
    if clear_credentials:
        embedded_username = ""
        embedded_password = ""
        source_needs_encryption = source_needs_encryption and "?" in source
    username = embedded_username or (username or "")
    password = embedded_password or (password or "")
    if not isinstance(username, str) or not isinstance(password, str):
        raise CameraConfigurationError("Camera credentials must be text")
    if len(username) > 256 or len(password) > 512:
        raise CameraConfigurationError("Camera credentials exceed the supported length")
    if (embedded_username or embedded_password) and (
        payload.get("username") or payload.get("password")
    ):
        raise CameraConfigurationError(
            "Provide camera credentials either in the URL or in separate fields"
        )

    fernet = _fernet(app)
    needs_encryption = bool(username or password or source_needs_encryption)
    if needs_encryption and fernet is None:
        raise CameraConfigurationError(
            "Set CAMERA_CREDENTIALS_KEY before saving camera credentials or URL tokens"
        )
    if needs_encryption:
        source_value = fernet.encrypt(source.encode("utf-8")).decode("ascii")
        username_value = fernet.encrypt(username.encode("utf-8")).decode("ascii")
        password_value = fernet.encrypt(password.encode("utf-8")).decode("ascii")
        source_encrypted = 1
        credentials_encrypted = 1
    else:
        source_value = source
        username_value = ""
        password_value = ""
        source_encrypted = 0
        credentials_encrypted = 0

    previous_values = previous or {}
    name = _required_text(payload, "name", previous_values.get("name"), 100)
    location = _optional_text(payload, "location", previous_values.get("location", ""), 200)
    sampling_fps = _number(
        payload.get("sampling_fps", previous_values.get("sampling_fps", app.config["LIVE_DEFAULT_SAMPLING_FPS"])),
        "sampling_fps",
        0.1,
        30.0,
    )
    threshold = _number(
        payload.get("threshold", previous_values.get("threshold", app.config["LIVE_DEFAULT_THRESHOLD"])),
        "threshold",
        0.0,
        1.0,
    )
    alerts_enabled = _boolean(
        payload.get("alerts_enabled", previous_values.get("alerts_enabled", True)),
        "alerts_enabled",
    )
    enabled = _boolean(payload.get("enabled", previous_values.get("enabled", True)), "enabled")
    recording_mode = payload.get(
        "recording_mode",
        previous_values.get("recording_mode", "off"),
    )
    if recording_mode not in ("off", "events", "continuous"):
        raise CameraConfigurationError("recording_mode must be off, events, or continuous")
    pre_event_seconds = _number(
        payload.get(
            "pre_event_seconds",
            previous_values.get("pre_event_seconds", app.config["LIVE_PRE_EVENT_SECONDS"]),
        ),
        "pre_event_seconds",
        0.0,
        10.0,
    )
    post_event_seconds = _number(
        payload.get(
            "post_event_seconds",
            previous_values.get("post_event_seconds", app.config["LIVE_POST_EVENT_SECONDS"]),
        ),
        "post_event_seconds",
        0.0,
        30.0,
    )
    persistence_frames = _integer(
        payload.get(
            "persistence_frames",
            previous_values.get("persistence_frames", app.config["LIVE_ALERT_PERSISTENCE"]),
        ),
        "persistence_frames",
        1,
        30,
    )
    cooldown_seconds = _number(
        payload.get(
            "cooldown_seconds",
            previous_values.get("cooldown_seconds", app.config["LIVE_ALERT_COOLDOWN_SECONDS"]),
        ),
        "cooldown_seconds",
        0.0,
        3600.0,
    )
    return {
        "name": name,
        "source": source,
        "source_display": source_display,
        "source_value": source_value,
        "source_encrypted": source_encrypted,
        "username_value": username_value,
        "password_value": password_value,
        "credentials_encrypted": credentials_encrypted,
        "location": location,
        "sampling_fps": sampling_fps,
        "threshold": threshold,
        "alerts_enabled": int(alerts_enabled),
        "enabled": int(enabled),
        "recording_mode": recording_mode,
        "pre_event_seconds": pre_event_seconds,
        "post_event_seconds": post_event_seconds,
        "persistence_frames": persistence_frames,
        "cooldown_seconds": cooldown_seconds,
    }


def _normalize_source(value):
    if isinstance(value, bool):
        raise CameraConfigurationError("Camera source must be a device index or stream URL")
    if isinstance(value, int):
        if value < 0 or value > 255:
            raise CameraConfigurationError("Camera device index must be between 0 and 255")
        value = str(value)
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise CameraConfigurationError("Camera source is required")
    value = value.strip()
    if value.isdecimal():
        device_index = int(value)
        if device_index > 255:
            raise CameraConfigurationError("Camera device index must be between 0 and 255")
        return str(device_index), "Camera device {}".format(device_index), "", "", False

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise CameraConfigurationError("Camera stream URL is invalid") from error
    if parsed.scheme.lower() not in ("rtsp", "rtsps", "http", "https") or not hostname:
        raise CameraConfigurationError(
            "Camera source must be a device index or an RTSP, HTTP, or HTTPS URL"
        )
    username = unquote(parsed.username or "")
    password = unquote(parsed.password or "")
    if parsed.username is not None or parsed.password is not None:
        host = "[{}]".format(hostname) if ":" in hostname else hostname
        if port is not None:
            host += ":{}".format(port)
        clean_netloc = host
    else:
        clean_netloc = parsed.netloc
    source = urlunsplit(
        (parsed.scheme.lower(), clean_netloc, parsed.path, parsed.query, "")
    )
    display_host = "[{}]".format(hostname) if ":" in hostname else hostname
    if port is not None:
        display_host += ":{}".format(port)
    display = "{}://{}{}".format(
        parsed.scheme.lower(),
        display_host,
        "/…" if parsed.path else "",
    )
    needs_encryption = bool(username or password or parsed.query)
    return source, display, username, password, needs_encryption


def _decode_camera(row, app):
    if row is None:
        return None
    camera = dict(row)
    fernet = _fernet(app)
    if camera["source_encrypted"]:
        camera["source"] = _decrypt(fernet, camera["source_value"])
        camera["username"] = _decrypt(fernet, camera["username_value"])
        camera["password"] = _decrypt(fernet, camera["password_value"])
    else:
        camera["source"] = camera["source_value"]
        camera["username"] = ""
        camera["password"] = ""
    if camera["username"] or camera["password"]:
        camera["source"] = _source_with_credentials(
            camera["source"],
            camera["username"],
            camera["password"],
        )
    del camera["source_value"]
    del camera["source_encrypted"]
    del camera["username_value"]
    del camera["password_value"]
    del camera["credentials_encrypted"]
    camera["alerts_enabled"] = bool(camera["alerts_enabled"])
    camera["enabled"] = bool(camera["enabled"])
    return camera


def _source_with_credentials(source, username, password):
    parsed = urlsplit(source)
    host = parsed.hostname or ""
    if ":" in host:
        host = "[{}]".format(host)
    if parsed.port is not None:
        host += ":{}".format(parsed.port)
    auth = quote(username, safe="")
    if password:
        auth += ":" + quote(password, safe="")
    return urlunsplit(
        (parsed.scheme, auth + "@" + host, parsed.path, parsed.query, "")
    )


def _fernet(app):
    key = app.config.get("CAMERA_CREDENTIALS_KEY")
    if not key:
        return None
    try:
        return Fernet(key.encode("ascii") if isinstance(key, str) else key)
    except (TypeError, ValueError) as error:
        raise CameraConfigurationError("CAMERA_CREDENTIALS_KEY is invalid") from error


def _decrypt(fernet, value):
    if fernet is None:
        raise CameraConfigurationError(
            "Camera credential decryption key is unavailable"
        )
    try:
        return fernet.decrypt(value.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, ValueError) as error:
        raise CameraConfigurationError(
            "Camera credentials could not be decrypted; verify CAMERA_CREDENTIALS_KEY"
        ) from error


def _source_display(value):
    return str(value)


def _resolve_app(app):
    if app is not None:
        return app
    from flask import current_app

    return current_app._get_current_object()


def _required_text(payload, key, previous, maximum):
    value = payload.get(key, previous)
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > maximum:
        raise CameraConfigurationError(
            "{} must be between 1 and {} characters".format(key, maximum)
        )
    return value.strip()


def _optional_text(payload, key, previous, maximum):
    value = payload.get(key, previous)
    if not isinstance(value, str) or len(value) > maximum:
        raise CameraConfigurationError(
            "{} must be text with at most {} characters".format(key, maximum)
        )
    return value.strip()


def _number(value, name, minimum, maximum):
    if isinstance(value, bool):
        raise CameraConfigurationError("{} must be numeric".format(name))
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise CameraConfigurationError("{} must be numeric".format(name)) from error
    if not math.isfinite(parsed) or parsed < minimum or parsed > maximum:
        raise CameraConfigurationError(
            "{} must be between {} and {}".format(name, minimum, maximum)
        )
    return parsed


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool):
        raise CameraConfigurationError("{} must be an integer".format(name))
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise CameraConfigurationError("{} must be an integer".format(name)) from error
    if parsed != value and str(parsed) != str(value):
        raise CameraConfigurationError("{} must be an integer".format(name))
    if parsed < minimum or parsed > maximum:
        raise CameraConfigurationError(
            "{} must be between {} and {}".format(name, minimum, maximum)
        )
    return parsed


def _boolean(value, name):
    if not isinstance(value, bool):
        raise CameraConfigurationError("{} must be a boolean".format(name))
    return value


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _decode_event(row):
    if row is None:
        return None
    event = dict(row)
    event["reviewed"] = bool(event["reviewed"])
    return event
