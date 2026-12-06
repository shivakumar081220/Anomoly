import json
import os
import shutil
import uuid
from datetime import datetime, timezone

from werkzeug.datastructures import FileStorage

from backend.database import connect as _connect
from backend.inference import validate_video
from backend.utils.file_utils import remove_storage_file, resolve_storage_path
from backend.utils.validation import sanitize_upload_filename, validate_job_id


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
                owner_id TEXT REFERENCES users(id) ON DELETE CASCADE,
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
        if "owner_id" not in columns:
            connection.execute(
                "ALTER TABLE analyses ADD COLUMN owner_id TEXT "
                "REFERENCES users(id) ON DELETE CASCADE"
            )
        if "created_at" in columns:
            connection.execute(
                "CREATE INDEX IF NOT EXISTS analyses_owner_created_idx "
                "ON analyses(owner_id, created_at DESC)"
            )


def store_video_upload(file_storage, app=None, owner_id=None):
    if app is None:
        from flask import current_app

        app = current_app
    if not isinstance(file_storage, FileStorage) or not file_storage.filename:
        raise ValueError("Select a video file to upload")

    filename = sanitize_upload_filename(file_storage.filename)
    job_id = str(uuid.uuid4())
    source_filename = "source" + os.path.splitext(filename)[1].lower()
    relative_path = analysis_artifact_relpath(
        {"id": job_id, "owner_id": owner_id},
        "uploads",
        source_filename,
    )
    destination = resolve_storage_path(app.config["STORAGE_DIR"], relative_path)
    job_upload_dir = os.path.dirname(destination)
    os.makedirs(job_upload_dir, exist_ok=False)

    try:
        file_storage.save(destination)
        if os.path.getsize(destination) > app.config["MAX_VIDEO_SIZE_BYTES"]:
            raise UploadTooLargeError("Video exceeds the 200 MiB upload limit")
        metadata = validate_video(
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
                "owner_id": owner_id,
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
        return get_analysis(job_id, app, owner_id=owner_id)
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
                owner_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                values.get("owner_id"),
                now,
                now,
            ),
        )


def get_analysis(job_id, app=None, owner_id=None):
    query = "SELECT * FROM analyses WHERE id = ?"
    parameters = [job_id]
    if owner_id is not None:
        query += " AND owner_id = ?"
        parameters.append(owner_id)
    with _connect(app) as connection:
        row = connection.execute(query, tuple(parameters)).fetchone()
    return _decode_row(row)


def list_analyses(limit=50, app=None, owner_id=None):
    clauses = []
    parameters = []
    if owner_id is not None:
        clauses.append("owner_id = ?")
        parameters.append(owner_id)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with _connect(app) as connection:
        if limit is None:
            rows = connection.execute(
                "SELECT * FROM analyses{} ORDER BY created_at DESC".format(where),
                tuple(parameters),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM analyses{} ORDER BY created_at DESC LIMIT ?".format(where),
                tuple(parameters + [limit]),
            ).fetchall()
    return [_decode_row(row) for row in rows]


def queue_analysis(job_id, app=None, owner_id=None):
    now = datetime.now(timezone.utc).isoformat()
    owner_clause = " AND owner_id = ?" if owner_id is not None else ""
    parameters = [now, job_id]
    if owner_id is not None:
        parameters.append(owner_id)
    with _connect(app) as connection:
        cursor = connection.execute(
            """
            UPDATE analyses
            SET status = 'queued', progress_stage = 'Queued for analysis',
                error_message = NULL, updated_at = ?
            WHERE id = ? AND status IN ('uploaded', 'failed'){}
            """.format(owner_clause),
            tuple(parameters),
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


def delete_analysis(job_id, app=None, owner_id=None):
    owner_clause = " AND owner_id = ?" if owner_id is not None else ""
    select_parameters = [job_id]
    if owner_id is not None:
        select_parameters.append(owner_id)
    with _connect(app) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM analyses WHERE id = ?{}".format(owner_clause),
            tuple(select_parameters),
        ).fetchone()
        record = _decode_row(row)
        if record is None:
            return None
        if record["status"] in ("queued", "processing"):
            raise RuntimeError("An analysis cannot be deleted while processing")

        cursor = connection.execute(
            """
            UPDATE analyses
            SET status = 'deleting', progress_stage = 'Removing analysis files',
                updated_at = ?
            WHERE id = ? AND status = ?{}
            """.format(owner_clause),
            tuple(
                [datetime.now(timezone.utc).isoformat(), job_id, record["status"]]
                + ([owner_id] if owner_id is not None else [])
            ),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("Analysis changed while deletion was starting")
        record["status"] = "deleting"
        delete_analysis_files(record, app)
        cursor = connection.execute(
            "DELETE FROM analyses WHERE id = ? AND status = 'deleting'{}".format(
                owner_clause
            ),
            tuple([job_id] + ([owner_id] if owner_id is not None else [])),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("Analysis changed while deletion was finishing")
    return record


def delete_analysis_files(record, app=None):
    if app is None:
        from flask import current_app

        app = current_app
    for relative_path in (record["original_relpath"], record["processed_relpath"]):
        if relative_path:
            remove_storage_file(app.config["STORAGE_DIR"], relative_path)

    for category in ("explanations", "clips", "evidence", "uploads"):
        directory = resolve_storage_path(
            app.config["STORAGE_DIR"],
            analysis_artifact_relpath(record, category),
        )
        if os.path.isdir(directory):
            shutil.rmtree(directory)


def dashboard_summary(app=None, owner_id=None):
    records = list_analyses(limit=None, app=app, owner_id=owner_id)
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
        "recent_reports": [
            record
            for record in completed
            if (record["result"] or {})
            .get("incident_report", {})
            .get("available")
        ][:5],
    }


def _decode_row(row):
    if row is None:
        return None
    record = dict(row)
    record["result"] = json.loads(record.pop("result_json")) if record["result_json"] else None
    return record


def analysis_artifact_relpath(record, category, filename=None):
    allowed_categories = {
        "uploads",
        "processed",
        "clips",
        "evidence",
        "explanations",
    }
    if category not in allowed_categories:
        raise ValueError("Unsupported analysis artifact category")
    job_id = validate_job_id(record["id"])
    owner_id = record.get("owner_id")
    owner_prefix = ""
    if owner_id is not None:
        owner_prefix = "users/{}/".format(validate_job_id(owner_id))
    if category == "processed":
        relative_path = "processed/{}.mp4".format(job_id)
    else:
        relative_path = "{}/{}".format(category, job_id)
        if filename is not None:
            relative_path += "/{}".format(filename)
    if category == "processed" and filename is not None:
        raise ValueError("Processed video paths do not accept a filename")
    if filename is not None and (
        not isinstance(filename, str)
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError("Invalid analysis artifact filename")
    return owner_prefix + relative_path
