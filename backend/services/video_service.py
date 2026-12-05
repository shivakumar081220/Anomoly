import json
import os
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from werkzeug.datastructures import FileStorage

from backend.services.preprocessing_service import inspect_video
from backend.utils.file_utils import remove_storage_file, resolve_storage_path
from backend.utils.validation import sanitize_upload_filename


_UNSET = object()
_UPDATABLE_FIELDS = {
    "status",
    "progress_stage",
    "processed_relpath",
    "result_json",
    "error_message",
    "processing_seconds",
}


class UploadTooLargeError(ValueError):
    pass


def initialize_database(app):
    for directory in (
        app.config["STORAGE_DIR"],
        app.config["UPLOAD_DIR"],
        app.config["PROCESSED_DIR"],
        app.config["CLIPS_DIR"],
        app.config["TEMP_DIR"],
        os.path.dirname(app.config["DATABASE_PATH"]),
    ):
        os.makedirs(directory, exist_ok=True)

    with _connect(app) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                original_relpath TEXT NOT NULL,
                processed_relpath TEXT,
                status TEXT NOT NULL,
                progress_stage TEXT,
                duration REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                fps REAL NOT NULL,
                result_json TEXT,
                error_message TEXT,
                processing_seconds REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(analyses)").fetchall()
        }
        if "progress_stage" not in columns:
            connection.execute(
                "ALTER TABLE analyses ADD COLUMN progress_stage TEXT"
            )


@contextmanager
def _connect(app=None):
    if app is None:
        from flask import current_app

        app = current_app
    connection = sqlite3.connect(app.config["DATABASE_PATH"], timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def store_video_upload(file_storage, app=None):
    if app is None:
        from flask import current_app

        app = current_app
    if not isinstance(file_storage, FileStorage) or not file_storage.filename:
        raise ValueError("Select a video file to upload")

    filename = sanitize_upload_filename(file_storage.filename)
    job_id = str(uuid.uuid4())
    job_upload_dir = os.path.join(app.config["UPLOAD_DIR"], job_id)
    os.makedirs(job_upload_dir, exist_ok=False)
    destination = os.path.join(job_upload_dir, filename)

    try:
        file_storage.save(destination)
        if os.path.getsize(destination) > app.config["MAX_VIDEO_SIZE_BYTES"]:
            raise UploadTooLargeError("Video exceeds the 200 MiB upload limit")
        metadata = inspect_video(
            destination,
            max_size_bytes=app.config["MAX_VIDEO_SIZE_BYTES"],
        )
        original_relpath = os.path.relpath(
            destination,
            app.config["STORAGE_DIR"],
        ).replace(os.sep, "/")
        create_analysis(
            {
                "id": job_id,
                "filename": filename,
                "original_relpath": original_relpath,
                "status": "uploaded",
                "duration": metadata["duration"],
                "width": metadata["width"],
                "height": metadata["height"],
                "fps": metadata["fps"],
            },
            app,
        )
        return get_analysis(job_id, app)
    except Exception:
        if os.path.isfile(destination):
            os.remove(destination)
        if os.path.isdir(job_upload_dir):
            os.rmdir(job_upload_dir)
        raise


def create_analysis(values, app=None):
    now = datetime.now(timezone.utc).isoformat()
    with _connect(app) as connection:
        connection.execute(
            """
            INSERT INTO analyses (
                id, filename, original_relpath, status, duration, width, height, fps,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                values["id"],
                values["filename"],
                values["original_relpath"],
                values["status"],
                values["duration"],
                values["width"],
                values["height"],
                values["fps"],
                now,
                now,
            ),
        )


def get_analysis(job_id, app=None):
    with _connect(app) as connection:
        row = connection.execute(
            "SELECT * FROM analyses WHERE id = ?",
            (job_id,),
        ).fetchone()
    return _decode_row(row)


def list_analyses(limit=50, app=None):
    with _connect(app) as connection:
        if limit is None:
            rows = connection.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_decode_row(row) for row in rows]


def queue_analysis(job_id, app=None):
    now = datetime.now(timezone.utc).isoformat()
    with _connect(app) as connection:
        cursor = connection.execute(
            """
            UPDATE analyses
            SET status = 'queued', progress_stage = 'Queued for analysis',
                error_message = NULL, updated_at = ?
            WHERE id = ? AND status IN ('uploaded', 'failed')
            """,
            (now, job_id),
        )
    return cursor.rowcount == 1


def update_analysis(job_id, app=None, **fields):
    invalid_fields = set(fields) - _UPDATABLE_FIELDS
    if invalid_fields:
        raise ValueError("Unsupported analysis update field")
    if not fields:
        return

    values = dict(fields)
    result = values.get("result_json", _UNSET)
    if result is not _UNSET and result is not None:
        values["result_json"] = json.dumps(result, allow_nan=False)
    values["updated_at"] = datetime.now(timezone.utc).isoformat()
    assignments = ", ".join("{} = ?".format(key) for key in values)
    parameters = list(values.values()) + [job_id]
    with _connect(app) as connection:
        cursor = connection.execute(
            "UPDATE analyses SET {} WHERE id = ?".format(assignments),
            parameters,
        )
    if cursor.rowcount != 1:
        raise LookupError("Analysis job was not found")


def delete_analysis(job_id, app=None):
    record = get_analysis(job_id, app)
    if record is None:
        return None
    if record["status"] in ("queued", "processing"):
        raise RuntimeError("An analysis cannot be deleted while processing")

    with _connect(app) as connection:
        connection.execute("DELETE FROM analyses WHERE id = ?", (job_id,))
    return record


def delete_analysis_files(record, app=None):
    if app is None:
        from flask import current_app

        app = current_app
    for relative_path in (record["original_relpath"], record["processed_relpath"]):
        if relative_path:
            remove_storage_file(app.config["STORAGE_DIR"], relative_path)

    explanation_directory = resolve_storage_path(
        app.config["STORAGE_DIR"],
        "explanations/{}".format(record["id"]),
    )
    if os.path.isdir(explanation_directory):
        shutil.rmtree(explanation_directory)

    clips_directory = resolve_storage_path(
        app.config["STORAGE_DIR"],
        "clips/{}".format(record["id"]),
    )
    if os.path.isdir(clips_directory):
        shutil.rmtree(clips_directory)

    upload_directory = resolve_storage_path(
        app.config["STORAGE_DIR"],
        "uploads/{}".format(record["id"]),
    )
    if os.path.isdir(upload_directory):
        os.rmdir(upload_directory)


def dashboard_summary(app=None):
    records = list_analyses(limit=None, app=app)
    completed = [record for record in records if record["status"] == "completed"]
    abnormal = sum(
        1
        for record in completed
        if record["result"] and record["result"]["is_anomaly"]
    )
    return {
        "total_analysed": len(completed),
        "normal_videos": len(completed) - abnormal,
        "abnormal_videos": abnormal,
        "processing_videos": sum(
            1 for record in records if record["status"] in ("queued", "processing")
        ),
        "recent": records[:5],
    }


def _decode_row(row):
    if row is None:
        return None
    record = dict(row)
    record["result"] = json.loads(record.pop("result_json")) if record["result_json"] else None
    return record
