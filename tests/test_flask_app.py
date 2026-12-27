import io
import sqlite3
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app import create_app
from backend.config import Config
from backend.utils.file_utils import resolve_storage_path
from backend.services.video_service import initialize_database


@pytest.fixture
def test_app(tmp_path):
    class TestConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")
        MAX_CONTENT_LENGTH = 2 * 1024 * 1024
        MAX_VIDEO_SIZE_BYTES = 1024 * 1024
        C3D_WEIGHTS_PATH = str(tmp_path / "missing-c3d.pickle")
        DETECTOR_WEIGHTS_PATH = str(tmp_path / "missing-detector.pt")

        @staticmethod
        def MODEL_LOADER(_config):
            return object()

        @staticmethod
        def INFERENCE_RUNNER(_input_path, output_path, _models):
            Path(output_path).write_bytes(b"processed-video")
            return np.asarray([0.05, 0.62, 0.71, 0.08]), 0.2, True, output_path

        @staticmethod
        def ANOMALY_CLIP_RUNNER(*_args, **_kwargs):
            return {
                "enabled": True,
                "available": True,
                "event_count": 0,
                "events": [],
                "archive_available": False,
                "message": "No synthetic anomaly clips.",
            }

    return create_app(TestConfig)


@pytest.fixture
def client(test_app):
    client = test_app.test_client()
    client.post("/login", data={"email": "admin@gmail.com", "password": "admin@123"})
    return client


@pytest.fixture
def video_bytes(tmp_path):
    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (32, 24),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoding is unavailable")
    for frame_index in range(20):
        frame = np.full((24, 32, 3), frame_index * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path.read_bytes()


def _upload(client, video_bytes, filename="sample.mp4"):
    return client.post(
        "/api/videos/upload",
        data={"file": (io.BytesIO(video_bytes), filename)},
        content_type="multipart/form-data",
    )


def test_flask_pages_and_health_endpoints(client):
    for path in ("/", "/dashboard", "/analyze", "/history"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.content_type.startswith("text/html")

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json["data"]["status"] == "ok"

    system = client.get("/api/system/status")
    assert system.status_code == 200
    assert system.json["data"]["models"]["ready"] is False


def test_upload_validates_format_and_corrupt_video(client, video_bytes):
    unsupported = _upload(client, b"not a video", "payload.txt")
    assert unsupported.status_code == 415
    assert unsupported.json["error"]["code"] == "unsupported_format"

    corrupt = _upload(client, b"not a video", "broken.mp4")
    assert corrupt.status_code == 400
    assert corrupt.json["error"]["code"] == "invalid_video"

    valid = _upload(client, video_bytes, "../../unsafe name.mp4")
    assert valid.status_code == 201
    assert valid.json["data"]["filename"] == "unsafe_name.mp4"
    assert "original_relpath" not in valid.json["data"]
    assert valid.json["data"]["status"] == "uploaded"


def test_upload_missing_file_and_oversize_video(client, test_app, video_bytes):
    missing = client.post("/api/videos/upload", data={})
    assert missing.status_code == 400

    test_app.config["MAX_VIDEO_SIZE_BYTES"] = 1
    oversized = _upload(client, video_bytes)
    assert oversized.status_code == 413
    assert oversized.json["error"]["code"] == "file_too_large"


def test_job_lifecycle_result_media_history_and_delete(client, test_app, video_bytes):
    upload = _upload(client, video_bytes)
    assert upload.status_code == 201
    job_id = upload.json["data"]["job_id"]

    started = client.post("/api/videos/analyze", json={"job_id": job_id})
    assert started.status_code == 202
    assert started.json["data"]["status"] == "queued"

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"

    result_response = client.get("/api/videos/result/" + job_id)
    assert result_response.status_code == 200
    result = result_response.json["data"]["result"]
    assert result["status"] == "abnormal"
    assert result["anomaly_score"] == pytest.approx(0.71)
    assert len(result["suspicious_intervals"]) == 1

    original = client.get("/api/videos/original/" + job_id)
    processed = client.get("/api/videos/processed/" + job_id)
    download = client.get("/api/videos/processed/" + job_id + "?download=1")
    assert original.status_code == 200
    assert len(original.data) == len(video_bytes)
    assert processed.status_code == 200
    assert processed.data == b"processed-video"
    assert "attachment" in download.headers["Content-Disposition"]

    history = client.get("/api/videos/history")
    assert len(history.json["data"]) == 1
    dashboard_client = test_app.test_client()
    dashboard_client.post("/login", data={"email": "admin@gmail.com", "password": "admin@123"})
    assert dashboard_client.get("/dashboard").status_code == 200

    deleted = client.delete("/api/videos/" + job_id)
    assert deleted.status_code == 200
    assert client.get("/api/videos/status/" + job_id).status_code == 404
    assert client.get("/api/videos/history").json["data"] == []


def test_explainability_option_requires_a_boolean(client, video_bytes):
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    response = client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "explainability": "true"},
    )
    assert response.status_code == 400
    assert client.get("/api/videos/status/" + job_id).json["data"]["status"] == "uploaded"


def test_explainability_failure_keeps_the_base_analysis_result(
    client,
    test_app,
    video_bytes,
):
    def fail_explanation(*_args):
        raise RuntimeError("synthetic Grad-CAM failure")

    test_app.config["EXPLAINABILITY_RUNNER"] = fail_explanation
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    assert client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "explainability": True},
    ).status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"

    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    assert result["status"] == "abnormal"
    assert result["explainability"]["available"] is False
    assert client.get("/api/videos/processed/" + job_id).status_code == 200


def test_explainability_timeline_and_heatmap_routes_are_job_scoped(
    client,
    test_app,
    video_bytes,
):
    def create_fake_explanation(_video_path, _models, *_args):
        output_dir = _args[-1]
        np.save(
            Path(output_dir) / "frame_scores.npy",
            np.linspace(0.01, 0.04, 20, dtype=np.float32),
        )
        (Path(output_dir) / "segment-01.jpg").write_bytes(b"synthetic-image")
        return {
            "enabled": True,
            "available": True,
            "method": "test Grad-CAM",
            "score_resolution": "Scores are mapped to decoded frames.",
            "segments": [
                {
                    "segment_index": 1,
                    "heatmap": {"filename": "segment-01.jpg"},
                }
            ],
        }

    test_app.config["EXPLAINABILITY_RUNNER"] = create_fake_explanation
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    queued = client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "explainability": True},
    )
    assert queued.status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"

    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    assert result["explainability"]["timeline_url"].endswith("?max_points=1200")
    image_url = result["explainability"]["segments"][0]["heatmap"]["url"]
    image = client.get(image_url)
    assert image.status_code == 200
    assert image.mimetype == "image/jpeg"
    assert image.data == b"synthetic-image"
    image.close()

    timeline = client.get(
        "/api/videos/timeline/{}?max_points=3".format(job_id)
    )
    assert timeline.status_code == 200
    assert timeline.json["data"]["frame_indices"] == [0, 9, 19]
    assert len(timeline.json["data"]["scores"]) == 3
    assert client.get(
        "/api/videos/timeline/{}?max_points=3000".format(job_id)
    ).status_code == 400

    assert client.delete("/api/videos/" + job_id).status_code == 200
    assert not (Path(test_app.config["STORAGE_DIR"]) / "explanations" / job_id).exists()


def test_clip_endpoints_zip_xai_links_and_deletion_cleanup(
    client,
    test_app,
    video_bytes,
):
    def create_clip_artifacts(
        _input_path,
        output_dir,
        _scores,
        threshold,
        _is_anomaly,
        _duration,
        original_filename,
        **_options
    ):
        output = Path(output_dir)
        output.mkdir(parents=True)
        clip = output / "anomaly_001.mp4"
        clip.write_bytes(b"synthetic-mp4")
        thumbnail = output / "anomaly_001.jpg"
        thumbnail.write_bytes(b"synthetic-jpeg")
        with zipfile.ZipFile(output / "anomaly_clips.zip", "w") as archive:
            archive.write(clip, arcname=clip.name)
        return {
            "enabled": True,
            "available": True,
            "event_count": 1,
            "events": [
                {
                    "event_id": "anomaly_001",
                    "filename": clip.name,
                    "thumbnail_filename": thumbnail.name,
                    "original_filename": original_filename,
                    "start_seconds": 1.0,
                    "end_seconds": 2.0,
                    "start_timestamp": "00:01",
                    "end_timestamp": "00:02",
                    "duration_seconds": 1.0,
                    "clip_start_seconds": 0.0,
                    "clip_end_seconds": 3.0,
                    "clip_duration_seconds": 3.0,
                    "maximum_score": 0.71,
                    "average_score": 0.66,
                    "threshold": threshold,
                    "contributing_segments": 2,
                    "segment_indexes": [1, 2],
                    "timestamp_resolution_seconds": 0.625,
                    "explanation": "Measured model scores exceeded its threshold.",
                    "heatmaps": [],
                }
            ],
            "archive_available": True,
            "archive_filename": "anomaly_clips.zip",
            "message": "Generated one anomaly clip.",
        }

    def create_explanation(_video_path, _models, *_args):
        output_dir = Path(_args[-1])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "segment-01.jpg").write_bytes(b"synthetic-heatmap")
        return {
            "enabled": True,
            "available": True,
            "segments": [
                {
                    "segment_index": 1,
                    "heatmap": {
                        "filename": "segment-01.jpg",
                        "timestamp_seconds": 1.0,
                        "timestamp_label": "00:01",
                        "segment_score": 0.62,
                        "threshold": 0.2,
                    },
                }
            ],
        }

    test_app.config["ANOMALY_CLIP_RUNNER"] = create_clip_artifacts
    test_app.config["EXPLAINABILITY_RUNNER"] = create_explanation
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    assert client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "explainability": True},
    ).status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status_response = client.get("/api/videos/status/" + job_id)
        if status_response.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status_response.json["data"]["status"] == "completed"
    assert status_response.json["data"]["progress_stage"] == "Analysis complete"

    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    event = result["anomaly_clips"]["events"][0]
    assert event["contributing_segments"] == 2
    assert event["heatmaps"][0]["url"].endswith("/segment-01.jpg")
    assert "original_relpath" not in result["anomaly_clips"]
    assert test_app.config["STORAGE_DIR"] not in str(result["anomaly_clips"])
    assert client.get(event["url"]).data == b"synthetic-mp4"
    assert "attachment" in client.get(event["download_url"]).headers[
        "Content-Disposition"
    ]
    assert client.get(event["thumbnail_url"]).data == b"synthetic-jpeg"
    assert client.get(event["heatmaps"][0]["url"]).data == b"synthetic-heatmap"

    clips_response = client.get("/api/videos/clips/" + job_id)
    assert clips_response.status_code == 200
    assert clips_response.json["data"]["events"][0]["url"] == event["url"]
    archive_response = client.get(
        "/api/videos/clips/{}/archive.zip".format(job_id)
    )
    assert archive_response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive_response.data)) as archive:
        assert archive.namelist() == ["anomaly_001.mp4"]
    archive_response.close()

    clip_directory = Path(test_app.config["CLIPS_DIR"]) / job_id
    assert clip_directory.is_dir()
    assert client.delete("/api/videos/" + job_id).status_code == 200
    assert not clip_directory.exists()


def test_api_rejects_invalid_and_duplicate_job_requests(client):
    assert client.get("/api/videos/status/not-a-uuid").status_code == 400
    assert client.get("/api/videos/result/not-a-uuid").status_code == 400
    assert client.post("/api/videos/analyze", json={"job_id": "not-a-uuid"}).status_code == 400
    assert client.get("/api/videos/status/00000000-0000-0000-0000-000000000000").status_code == 404
    wrong_method = client.put("/api/health")
    assert wrong_method.status_code == 405
    assert wrong_method.json["success"] is False


def test_storage_path_rejects_traversal(tmp_path):
    with pytest.raises(ValueError, match="Invalid storage path"):
        resolve_storage_path(str(tmp_path), "../outside.mp4")


def test_existing_history_database_gets_progress_stage_column(tmp_path):
    database_path = tmp_path / "existing-history.sqlite3"
    with sqlite3.connect(str(database_path)) as connection:
        connection.execute(
            "CREATE TABLE analyses (id TEXT PRIMARY KEY, status TEXT NOT NULL)"
        )

    from flask import Flask

    app = Flask(__name__)
    storage_dir = tmp_path / "storage"
    app.config.update(
        STORAGE_DIR=str(storage_dir),
        UPLOAD_DIR=str(storage_dir / "uploads"),
        PROCESSED_DIR=str(storage_dir / "processed"),
        CLIPS_DIR=str(storage_dir / "clips"),
        TEMP_DIR=str(storage_dir / "temp"),
        DATABASE_PATH=str(database_path),
    )
    initialize_database(app)

    with sqlite3.connect(str(database_path)) as connection:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(analyses)").fetchall()
        }
    assert "progress_stage" in columns


def test_analysis_cannot_be_submitted_twice_or_deleted_while_active(client, test_app, video_bytes):
    started_loading = threading.Event()
    release_loader = threading.Event()

    def wait_for_models(_config):
        started_loading.set()
        release_loader.wait(timeout=5)
        return object()

    test_app.config["MODEL_LOADER"] = wait_for_models
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    try:
        first = client.post("/api/videos/analyze", json={"job_id": job_id})
        assert first.status_code == 202
        assert started_loading.wait(timeout=2)
        second = client.post("/api/videos/analyze", json={"job_id": job_id})
        assert second.status_code == 409
        deletion = client.delete("/api/videos/" + job_id)
        assert deletion.status_code == 409
    finally:
        release_loader.set()

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"
