import io
import json
import os
import shutil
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
from backend.services import auth_service, video_service
from backend.utils.file_utils import resolve_storage_path
from backend.services.video_service import initialize_database


def test_backend_module_exposes_flask_application_factory():
    from flask import Flask

    from backend.app import app as flask_app, create_app as backend_create_app

    assert isinstance(flask_app, Flask)
    assert backend_create_app is create_app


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
    return _authenticated_client(test_app)[0]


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


def _authenticated_client(app, username="primary", email="primary@example.test"):
    user = auth_service.register_user(
        username,
        email,
        "Secure test password 42!",
        app,
    )
    client = app.test_client()
    client.get("/login")
    with client.session_transaction() as session:
        token = session["_csrf_token"]
    response = client.post(
        "/login",
        data={
            "email": email,
            "password": "Secure test password 42!",
            "csrf_token": token,
        },
    )
    assert response.status_code == 302
    client.get("/dashboard")
    with client.session_transaction() as session:
        client.environ_base["HTTP_X_CSRF_TOKEN"] = session["_csrf_token"]
    return client, user


def test_flask_pages_and_health_endpoints(client):
    for path in ("/", "/dashboard", "/analyze", "/history", "/about"):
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
    test_app.config["EVENT_CLASSIFIER_CHECKPOINT_PATH"] = ""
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
    with sqlite3.connect(test_app.config["DATABASE_PATH"]) as connection:
        original_result_json = connection.execute(
            "SELECT result_json FROM analyses WHERE id = ?",
            (job_id,),
        ).fetchone()[0]
        malformed_result = json.loads(original_result_json)
        malformed_result["scores"][0] = float("nan")
        connection.execute(
            "UPDATE analyses SET result_json = ? WHERE id = ?",
            (json.dumps(malformed_result), job_id),
        )
    try:
        malformed_result_response = client.get("/api/videos/result/" + job_id)
        assert malformed_result_response.status_code == 500
        assert malformed_result_response.json["error"]["code"] == "invalid_result"
        assert (
            malformed_result_response.json["error"]["message"]
            == "Stored anomaly score data is malformed"
        )
        assert str(test_app.config["STORAGE_DIR"]) not in (
            malformed_result_response.get_data(as_text=True)
        )
    finally:
        with sqlite3.connect(test_app.config["DATABASE_PATH"]) as connection:
            connection.execute(
                "UPDATE analyses SET result_json = ? WHERE id = ?",
                (original_result_json, job_id),
            )
    assert result["status"] == "abnormal"
    assert result["anomaly_score"] == pytest.approx(0.71)
    assert result["scores"] == pytest.approx([0.05, 0.62, 0.71, 0.08])
    assert len(result["suspicious_intervals"]) == 1
    assert result["temporal_localization"]["segment_count"] == 4
    assert result["temporal_localization"]["intervals"][0]["start_seconds"] == pytest.approx(0.625)
    assert result["evidence"]["available"] is True
    assert result["evidence"]["frames"]
    assert result["incident_explanations"][0]["event_classification"]["status"] == "unclassified"
    evidence_response = client.get(result["evidence"]["frames"][0]["url"])
    assert evidence_response.status_code == 200
    assert evidence_response.mimetype == "image/jpeg"
    evidence_response.close()
    report_response = client.get(result["incident_report"]["download_url"])
    assert report_response.status_code == 200
    assert report_response.mimetype == "application/json"
    incident_report = report_response.get_json()
    assert incident_report["anomaly"]["segment_scores"] == result["scores"]
    assert incident_report["anomaly"]["threshold"] == result["threshold"]
    assert incident_report["analysis_id"] == job_id
    assert incident_report["analysis_date"] == incident_report["processing"]["completed_at"]
    assert incident_report["anomaly"]["detected_interval_count"] == len(
        incident_report["anomaly"]["temporal_localization"]["intervals"]
    )
    assert "requires human review" in incident_report["human_review_disclaimer"]
    assert (
        incident_report["anomaly"]["temporal_localization"]["intervals"]
        == result["temporal_localization"]["intervals"]
    )
    assert incident_report["event_classification"] == result["event_classification"]
    assert incident_report["incident_explanations"] == result["incident_explanations"]
    assert [
        item["timestamp_seconds"] for item in incident_report["evidence"]["frames"]
    ] == [
        item["timestamp_seconds"] for item in result["evidence"]["frames"]
    ]
    assert incident_report["video"]["frame_count"] == 20
    report_response.close()
    assert client.get("/api/videos/evidence/{}/../bad.jpg".format(job_id)).status_code == 404
    assert result["activity_classification_seconds"] >= 0
    assert result["event_classification"]["status"] == "unclassified"
    assert result["event_classification"]["event_category"] is None
    assert result["object_detection"]["status"] == "disabled"
    results_page = client.get("/results/" + job_id)
    assert results_page.status_code == 200
    assert b'id="event-classification-panel"' in results_page.data
    assert b'id="incident-evidence-panel"' in results_page.data

    original = client.get("/api/videos/original/" + job_id)
    processed = client.get("/api/videos/processed/" + job_id)
    download = client.get("/api/videos/processed/" + job_id + "?download=1")
    assert original.status_code == 200
    assert len(original.data) == len(video_bytes)
    assert processed.status_code == 200
    assert processed.data == b"processed-video"
    assert "attachment" in download.headers["Content-Disposition"]
    original.close()
    processed.close()
    download.close()

    history = client.get("/api/videos/history")
    assert len(history.json["data"]) == 1
    assert test_app.test_client().get("/dashboard").status_code == 302

    record = video_service.get_analysis(job_id, test_app)
    evidence_directory = resolve_storage_path(
        test_app.config["STORAGE_DIR"],
        video_service.analysis_artifact_relpath(record, "evidence"),
    )
    shutil.rmtree(evidence_directory)
    assert client.get(result["evidence"]["frames"][0]["url"]).status_code == 404
    assert client.get(result["incident_report"]["download_url"]).status_code == 404

    deleted = client.delete("/api/videos/" + job_id)
    assert deleted.status_code == 200
    assert not Path(evidence_directory).exists()
    assert client.get("/api/videos/status/" + job_id).status_code == 404
    assert client.get("/api/videos/history").json["data"] == []


def test_analysis_and_artifacts_are_isolated_between_users(
    client,
    test_app,
    video_bytes,
):
    other_client, other_user = _authenticated_client(
        test_app,
        "secondary",
        "secondary@example.test",
    )
    upload = _upload(client, video_bytes)
    assert upload.status_code == 201
    job_id = upload.json["data"]["job_id"]
    assert client.post("/api/videos/analyze", json={"job_id": job_id}).status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"
    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    evidence_url = result["evidence"]["frames"][0]["url"]

    with client.session_transaction() as session:
        owner_id = session["user_id"]
    record = video_service.get_analysis(job_id, test_app)
    assert record["owner_id"] == owner_id
    assert record["original_relpath"].startswith("users/{}/".format(owner_id))
    assert other_user["id"] != owner_id
    assert other_client.get("/api/videos/history").json["data"] == []

    forbidden_paths = (
        "/api/videos/status/" + job_id,
        "/api/videos/result/" + job_id,
        "/api/videos/original/" + job_id,
        "/api/videos/processed/" + job_id,
        "/api/videos/report/" + job_id,
        evidence_url,
        "/api/videos/clips/" + job_id,
        "/api/videos/explanations/{}/segment-00.jpg".format(job_id),
        "/results/" + job_id,
    )
    for path in forbidden_paths:
        assert other_client.get(path).status_code == 404
    assert other_client.post(
        "/api/videos/analyze",
        json={"job_id": job_id},
    ).status_code == 404

    report_response = client.get("/api/videos/report/" + job_id)
    assert report_response.status_code == 200
    assert str(test_app.config["STORAGE_DIR"]) not in report_response.get_data(
        as_text=True
    )
    assert other_client.delete("/api/videos/" + job_id).status_code == 404
    assert client.get("/api/videos/status/" + job_id).status_code == 200


def test_delete_cleanup_failure_keeps_analysis_available_for_retry(
    client,
    test_app,
    video_bytes,
    monkeypatch,
):
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    original_cleanup = video_service.delete_analysis_files

    def fail_cleanup(_record, _app=None):
        raise PermissionError("test file is still open")

    monkeypatch.setattr(video_service, "delete_analysis_files", fail_cleanup)
    failed_delete = client.delete("/api/videos/" + job_id)

    assert failed_delete.status_code == 500
    assert failed_delete.json["error"]["code"] == "delete_failed"
    assert video_service.get_analysis(job_id, test_app)["status"] == "uploaded"
    assert client.get("/api/videos/status/" + job_id).status_code == 200

    monkeypatch.setattr(video_service, "delete_analysis_files", original_cleanup)
    retried_delete = client.delete("/api/videos/" + job_id)

    assert retried_delete.status_code == 200
    assert video_service.get_analysis(job_id, test_app) is None
    record_path = Path(test_app.config["STORAGE_DIR"]) / "users"
    assert not any(path.name == job_id for path in record_path.rglob(job_id))


@pytest.mark.skipif(os.name != "nt", reason="Windows locks files during active downloads")
def test_delete_with_open_evidence_download_can_be_retried(
    client,
    test_app,
    video_bytes,
):
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    assert client.post("/api/videos/analyze", json={"job_id": job_id}).status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"
    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]

    evidence_response = client.get(
        result["evidence"]["frames"][0]["url"],
        buffered=False,
    )
    report_response = client.get(
        result["incident_report"]["download_url"],
        buffered=False,
    )
    blocked_delete = client.delete("/api/videos/" + job_id)
    assert blocked_delete.status_code == 500
    assert video_service.get_analysis(job_id, test_app)["status"] == "completed"

    evidence_response.close()
    report_response.close()
    retried_delete = client.delete("/api/videos/" + job_id)

    assert retried_delete.status_code == 200
    assert video_service.get_analysis(job_id, test_app) is None
    storage = Path(test_app.config["STORAGE_DIR"])
    with client.session_transaction() as session:
        record = {"id": job_id, "owner_id": session["user_id"]}
    job_paths = (
        Path(resolve_storage_path(
            str(storage),
            video_service.analysis_artifact_relpath(record, "uploads"),
        )),
        Path(resolve_storage_path(
            str(storage),
            video_service.analysis_artifact_relpath(record, "processed"),
        )),
        Path(resolve_storage_path(
            str(storage),
            video_service.analysis_artifact_relpath(record, "clips"),
        )),
        Path(resolve_storage_path(
            str(storage),
            video_service.analysis_artifact_relpath(record, "explanations"),
        )),
        Path(resolve_storage_path(
            str(storage),
            video_service.analysis_artifact_relpath(record, "evidence"),
        )),
    )
    assert all(not path.exists() for path in job_paths)


def test_two_simultaneously_submitted_jobs_complete_without_artifact_collisions(
    client,
    test_app,
    video_bytes,
):
    first_job = _upload(client, video_bytes, "first.mp4").json["data"]["job_id"]
    second_job = _upload(client, video_bytes, "second.mp4").json["data"]["job_id"]
    first_submit = client.post("/api/videos/analyze", json={"job_id": first_job})
    second_submit = client.post("/api/videos/analyze", json={"job_id": second_job})
    assert first_submit.status_code == second_submit.status_code == 202

    pending = {first_job, second_job}
    deadline = time.monotonic() + 5
    while pending and time.monotonic() < deadline:
        for job_id in tuple(pending):
            status = client.get("/api/videos/status/" + job_id)
            if status.json["data"]["status"] in ("completed", "failed"):
                assert status.json["data"]["status"] == "completed"
                pending.remove(job_id)
        time.sleep(0.02)
    assert not pending

    first_result = client.get("/api/videos/result/" + first_job).json["data"]["result"]
    second_result = client.get("/api/videos/result/" + second_job).json["data"]["result"]
    assert first_result["scores"] == second_result["scores"]
    for job_id, result in ((first_job, first_result), (second_job, second_result)):
        assert result["incident_report"]["available"] is True
        assert result["evidence"]["available"] is True
        evidence_response = client.get(result["evidence"]["frames"][0]["url"])
        report_response = client.get(result["incident_report"]["download_url"])
        assert evidence_response.status_code == 200
        assert report_response.status_code == 200
        assert report_response.get_json()["report_id"] == job_id
        assert all(
            frame["url"].startswith("/api/videos/evidence/{}/".format(job_id))
            for frame in result["evidence"]["frames"]
        )
        evidence_response.close()
        report_response.close()
    assert first_job != second_job
    assert client.delete("/api/videos/" + first_job).status_code == 200
    assert client.delete("/api/videos/" + second_job).status_code == 200


def test_report_write_failure_does_not_fail_anomaly_detection(
    client,
    test_app,
    video_bytes,
):
    def fail_report_write(_report, _path):
        raise OSError("simulated report storage failure")

    test_app.config["INCIDENT_REPORT_WRITER"] = fail_report_write
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    assert client.post("/api/videos/analyze", json={"job_id": job_id}).status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)

    assert status.json["data"]["status"] == "completed"
    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    assert result["scores"] == pytest.approx([0.05, 0.62, 0.71, 0.08])
    assert result["incident_report"]["available"] is False
    assert client.get("/api/videos/report/" + job_id).status_code == 404
    assert client.delete("/api/videos/" + job_id).status_code == 200


def test_event_classification_result_is_returned_by_flask(
    client,
    test_app,
    video_bytes,
):
    test_app.config["EVENT_CLASSIFICATION_RUNNER"] = lambda *_args, **_kwargs: {
        "status": "classified",
        "event_category": "xd_violence::Explosion",
        "confidence": 0.91,
        "reason": None,
        "model_version": "test-event-v1",
        "dataset_versions": {"xd_violence": 2},
        "segment_index": 12,
        "timestamp": 1.25,
        "confidence_is_calibrated": False,
    }
    upload = _upload(client, video_bytes)
    job_id = upload.json["data"]["job_id"]
    assert client.post("/api/videos/analyze", json={"job_id": job_id}).status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"

    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    assert result["scores"] == pytest.approx([0.05, 0.62, 0.71, 0.08])
    assert result["event_classification"]["event_category"] == "xd_violence::Explosion"
    assert result["event_classification"]["dataset_versions"] == {"xd_violence": 2}


def test_explainability_option_requires_a_boolean(client, video_bytes):
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    response = client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "explainability": "true"},
    )
    assert response.status_code == 400
    assert client.get("/api/videos/status/" + job_id).json["data"]["status"] == "uploaded"

    object_detection_response = client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "object_detection": "true"},
    )
    assert object_detection_response.status_code == 400
    assert client.get("/api/videos/status/" + job_id).json["data"]["status"] == "uploaded"


def test_legacy_analysis_result_without_optional_model_fields_remains_available(
    client,
    test_app,
    video_bytes,
):
    from backend.services import video_service

    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    legacy_result = {
        "is_anomaly": True,
        "status": "abnormal",
        "anomaly_score": 0.71,
        "threshold": 0.2,
        "scores": [0.05, 0.62, 0.71, 0.08],
        "duration": 2.5,
        "processing_seconds": 1.0,
        "alarm_triggered": True,
        "suspicious_intervals": [],
    }
    video_service.update_analysis(
        job_id,
        test_app,
        status="completed",
        processed_relpath=video_service.analysis_artifact_relpath(
            video_service.get_analysis(job_id, test_app),
            "processed",
        ),
        result_json=legacy_result,
        processing_seconds=1.0,
    )

    response = client.get("/api/videos/result/" + job_id)
    assert response.status_code == 200
    assert response.json["data"]["result"] == legacy_result
    assert (
        response.json["data"]["media"]["annotated"]
        == response.json["data"]["media"]["processed"]
    )
    assert client.get("/results/" + job_id).status_code == 200


def test_requested_object_detection_enrichment_is_stored_without_changing_scores(
    client,
    test_app,
    video_bytes,
):
    def detect_objects(*_args, **_kwargs):
        return {
            "status": "completed",
            "frames_processed": 1,
            "detections": [
                {
                    "frame_index": 10,
                    "timestamp": 1.25,
                    "anomaly_score": 0.62,
                    "anomaly_associated": True,
                    "objects": [
                        {
                            "class_name": "person",
                            "confidence": 0.91,
                            "bbox": {"x1": 1, "y1": 2, "x2": 20, "y2": 22},
                        }
                    ],
                }
            ],
        }

    annotation_calls = []
    test_app.config["OBJECT_DETECTION_RUNNER"] = detect_objects
    test_app.config["OBJECT_VIDEO_ANNOTATOR"] = (
        lambda *_args: annotation_calls.append(True)
    )
    job_id = _upload(client, video_bytes).json["data"]["job_id"]
    response = client.post(
        "/api/videos/analyze",
        json={"job_id": job_id, "object_detection": True},
    )
    assert response.status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get("/api/videos/status/" + job_id)
        if status.json["data"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert status.json["data"]["status"] == "completed"

    result = client.get("/api/videos/result/" + job_id).json["data"]["result"]
    assert result["scores"] == pytest.approx([0.05, 0.62, 0.71, 0.08])
    assert result["object_detection"]["status"] == "completed"
    assert result["object_detection"]["annotation_status"] == "completed"
    assert result["object_detection"]["processing_seconds"] >= 0
    assert result["object_detection"]["annotation_seconds"] >= 0
    assert result["object_detection"]["detections"][0]["objects"][0]["bbox"] == {
        "x1": 1,
        "y1": 2,
        "x2": 20,
        "y2": 22,
    }
    assert annotation_calls == [True]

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

    record = video_service.get_analysis(job_id, test_app)
    explanation_directory = Path(
        resolve_storage_path(
            test_app.config["STORAGE_DIR"],
            video_service.analysis_artifact_relpath(record, "explanations"),
        )
    )
    timeline_path = explanation_directory / "frame_scores.npy"
    timeline_path.write_bytes(b"not a valid NumPy timeline")
    malformed_timeline = client.get(
        "/api/videos/timeline/{}?max_points=3".format(job_id)
    )
    assert malformed_timeline.status_code == 500
    assert malformed_timeline.json["error"]["code"] == "timeline_unavailable"
    assert str(test_app.config["STORAGE_DIR"]) not in malformed_timeline.get_data(
        as_text=True
    )
    np.save(timeline_path, np.array([[0.01, 0.02]], dtype=np.float32))
    malformed_shape = client.get(
        "/api/videos/timeline/{}?max_points=3".format(job_id)
    )
    assert malformed_shape.status_code == 500
    assert malformed_shape.json["error"]["code"] == "timeline_unavailable"
    np.save(
        timeline_path,
        np.array([0.01, np.nan, 0.03], dtype=np.float32),
    )
    nonfinite_timeline = client.get(
        "/api/videos/timeline/{}?max_points=3".format(job_id)
    )
    assert nonfinite_timeline.status_code == 500
    assert nonfinite_timeline.json["error"]["code"] == "timeline_unavailable"

    assert client.delete("/api/videos/" + job_id).status_code == 200
    assert not explanation_directory.exists()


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

    record = video_service.get_analysis(job_id, test_app)
    clip_directory = Path(
        resolve_storage_path(
            test_app.config["STORAGE_DIR"],
            video_service.analysis_artifact_relpath(record, "clips"),
        )
    )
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


def test_storage_path_rejects_symlink_escape(tmp_path):
    storage_root = tmp_path / "storage"
    outside = tmp_path / "outside"
    storage_root.mkdir()
    outside.mkdir()
    link = storage_root / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("Directory symlinks are unavailable on this system")
    with pytest.raises(ValueError, match="Invalid storage path"):
        resolve_storage_path(str(storage_root), "linked/secret.mp4")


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


def test_shared_database_connection_rolls_back_failed_transactions(tmp_path):
    from backend.database import connect
    from flask import Flask

    database_path = tmp_path / "transactions.sqlite3"
    with sqlite3.connect(str(database_path)) as connection:
        connection.execute("CREATE TABLE entries (value TEXT NOT NULL)")

    app = Flask(__name__)
    app.config["DATABASE_PATH"] = str(database_path)
    with pytest.raises(RuntimeError, match="abort transaction"):
        with connect(app) as connection:
            connection.execute("INSERT INTO entries VALUES ('uncommitted')")
            raise RuntimeError("abort transaction")

    with sqlite3.connect(str(database_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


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
