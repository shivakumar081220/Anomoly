import os
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from cryptography.fernet import Fernet

import backend.inference as inference
from backend.app import create_app
from backend.config import Config
from backend.services import auth_service, camera_service, live_monitor_service
from backend.utils.file_utils import resolve_storage_path


@pytest.fixture
def live_app(tmp_path):
    class LiveTestConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")
        CAMERA_CREDENTIALS_KEY = Fernet.generate_key().decode("ascii")
        CAMERA_ALLOWED_IPS = "192.0.2.10,192.0.2.11"
        CAMERA_ALLOWED_PORTS = "80,443,322,554,8554"
        CAMERA_API_KEY = "test-camera-api-key"
        MAX_CONCURRENT_CAMERAS = 2
        LIVE_FEATURE_WINDOW = 1
        LIVE_SCORE_SMOOTHING_WINDOW = 1
        LIVE_ALERT_PERSISTENCE = 2
        LIVE_DEFAULT_SAMPLING_FPS = 20
        LIVE_DEFAULT_THRESHOLD = 0.1

    app = create_app(LiveTestConfig)
    test_user = auth_service.register_user(
        "live-test-user",
        "live-test@example.test",
        "Secure live test 42!",
        app,
    )
    app.config["TEST_USER_ID"] = test_user["id"]
    yield app
    app.extensions["live_monitor_manager"].shutdown()


@pytest.fixture
def live_client(live_app):
    client = live_app.test_client()
    client.get("/login")
    with client.session_transaction() as session:
        token = session["_csrf_token"]
    response = client.post(
        "/login",
        data={
            "email": "live-test@example.test",
            "password": "Secure live test 42!",
            "csrf_token": token,
        },
    )
    assert response.status_code == 302
    client.get("/dashboard")
    with client.session_transaction() as session:
        client.environ_base["HTTP_X_CSRF_TOKEN"] = session["_csrf_token"]
    return client


def _create_camera(app, name="Test camera", source="0", **values):
    payload = {
        "name": name,
        "source": source,
        "sampling_fps": 20,
        "threshold": 0.1,
        "persistence_frames": 2,
        "cooldown_seconds": 0,
    }
    payload.update(values)
    return camera_service.create_camera(
        payload,
        app,
        owner_id=app.config["TEST_USER_ID"],
    )


def _create_event(app, camera, **values):
    data = {
        "detected_at": "2025-01-01T10:00:00.000+00:00",
        "start_at": "2025-01-01T09:59:58.000+00:00",
        "end_at": "2025-01-01T10:00:03.000+00:00",
        "maximum_score": 0.8,
        "average_score": 0.6,
        "threshold": 0.1,
        "severity": "high",
        "status": "closed",
    }
    data.update(values)
    return camera_service.create_live_event(camera, data, app)


def test_camera_secrets_are_encrypted_and_not_returned(live_app, live_client):
    camera = _create_camera(
        live_app,
        source="rtsp://operator:s3cret@192.0.2.10:554/stream",
    )
    assert camera["username"] == "operator"
    assert camera["password"] == "s3cret"
    assert "operator" not in camera["source_display"]
    assert "s3cret" not in camera["source_display"]

    with sqlite3.connect(live_app.config["DATABASE_PATH"]) as connection:
        row = connection.execute(
            "SELECT source_value, username_value, password_value FROM cameras WHERE id=?",
            (camera["id"],),
        ).fetchone()
    assert all(value for value in row)
    assert all("s3cret" not in value and "operator" not in value for value in row)

    response = live_client.get("/api/cameras")
    assert response.status_code == 200
    public = response.json["data"]["cameras"][0]
    assert public["has_credentials"] is True
    assert "source" not in public
    assert "username" not in public
    assert "password" not in public
    assert "operator" not in response.get_data(as_text=True)
    assert "s3cret" not in response.get_data(as_text=True)


def test_changing_camera_source_does_not_reuse_old_credentials(live_app):
    camera = _create_camera(
        live_app,
        source="rtsp://operator:s3cret@192.0.2.10/stream",
    )
    updated = camera_service.update_camera(
        camera["id"],
        {"source": "rtsp://192.0.2.11/stream"},
        live_app,
    )
    assert updated["source"] == "rtsp://192.0.2.11/stream"
    assert updated["username"] == ""
    assert updated["password"] == ""


def test_legacy_hostname_camera_can_be_updated_to_allowlisted_ip(live_app):
    camera = _create_camera(live_app, source="rtsp://192.0.2.10/stream")
    with sqlite3.connect(live_app.config["DATABASE_PATH"]) as connection:
        connection.execute(
            "UPDATE cameras SET source_value = ?, source_display = ? WHERE id = ?",
            (
                "rtsp://legacy-camera.example/stream",
                "rtsp://legacy-camera.example/…",
                camera["id"],
            ),
        )

    updated = camera_service.update_camera(
        camera["id"],
        {"source": "rtsp://192.0.2.11/stream"},
        live_app,
    )
    assert updated["source"] == "rtsp://192.0.2.11/stream"


def test_camera_source_validation_and_credential_key_requirement(live_app):
    with pytest.raises(camera_service.CameraConfigurationError):
        camera_service.create_camera({"name": "Bad", "source": "file:///etc/passwd"}, live_app)

    live_app.config["CAMERA_CREDENTIALS_KEY"] = None
    with pytest.raises(camera_service.CameraConfigurationError, match="CAMERA_CREDENTIALS_KEY"):
        _create_camera(live_app, source="rtsp://user:secret@192.0.2.10/stream")


def test_network_camera_requires_allowlisted_literal_ip(live_app, live_client):
    allowed = _create_camera(live_app, source="rtsp://192.0.2.10:554/stream")
    for source in (
        "rtsp://camera.example/stream",
        "http://192.0.2.12/snapshot.jpg",
        "http://192.0.2.10:22/admin",
        "http://127.0.0.1:8080/admin",
        "http://169.254.169.254/latest/meta-data/",
    ):
        with pytest.raises(camera_service.CameraConfigurationError):
            _create_camera(live_app, source=source)

    invoked = []

    def capture_factory(*_args):
        invoked.append(True)
        raise AssertionError("A blocked camera source must not be opened")

    live_app.config["CAMERA_ALLOWED_IPS"] = ""
    response = live_client.post(
        "/api/cameras/{}/test".format(allowed["id"]),
        json={},
    )
    assert response.status_code == 400
    with pytest.raises(camera_service.CameraConfigurationError):
        live_monitor_service.test_camera_connection(
            allowed,
            live_app.config,
            capture_factory=capture_factory,
        )
    with pytest.raises(camera_service.CameraConfigurationError):
        live_app.extensions["live_monitor_manager"].start_camera(allowed["id"])
    assert invoked == []


def test_allowlisted_camera_ip_is_required_when_starting_saved_camera(live_app):
    camera = _create_camera(live_app, source="rtsp://192.0.2.11/stream")
    live_app.config["CAMERA_ALLOWED_IPS"] = "192.0.2.10"
    with pytest.raises(camera_service.CameraConfigurationError):
        live_app.extensions["live_monitor_manager"].start_camera(camera["id"])


def test_camera_api_requires_user_session_even_with_legacy_api_key(
    live_app,
    live_client,
):
    anonymous = live_app.test_client()
    denied = anonymous.get(
        "/api/cameras",
        environ_base={"REMOTE_ADDR": "192.0.2.10"},
    )
    assert denied.status_code == 401
    key_alone = anonymous.get(
        "/api/cameras",
        headers={"X-Camera-API-Key": "test-camera-api-key"},
        environ_base={"REMOTE_ADDR": "192.0.2.10"},
    )
    assert key_alone.status_code == 401
    allowed = live_client.get(
        "/api/cameras",
        environ_base={"REMOTE_ADDR": "192.0.2.10"},
    )
    assert allowed.status_code == 200
    assert "camera_access" not in allowed.headers.get("Set-Cookie", "")


def test_live_pages_and_status_api_are_available(live_client):
    for path in ("/live", "/cameras", "/events"):
        response = live_client.get(path)
        assert response.status_code == 200
        assert response.content_type.startswith("text/html")
    response = live_client.get("/api/live/status")
    assert response.status_code == 200
    assert response.json["data"]["cameras"] == []


def test_event_creation_filter_review_and_media_routes(live_app, live_client):
    camera = _create_camera(live_app)
    event = _create_event(live_app, camera)
    assert event["id"]

    relative = camera_service.live_storage_relpath(
        camera,
        "events",
        camera["id"],
        "clip.mp4",
    )
    clip_path = resolve_storage_path(live_app.config["STORAGE_DIR"], relative)
    os.makedirs(os.path.dirname(clip_path), exist_ok=True)
    Path(clip_path).write_bytes(b"mock-mp4")
    camera_service.update_live_event(
        event["id"],
        live_app,
        clip_relpath=relative,
    )

    response = live_client.get(
        "/api/live/events?status=closed&severity=high&reviewed=false"
    )
    assert response.status_code == 200
    listed = response.json["data"]
    assert len(listed) == 1
    assert listed[0]["id"] == event["id"]
    assert listed[0]["has_clip"] is True
    assert listed[0]["clip_url"].endswith("/clip")
    assert "clip_relpath" not in listed[0]

    detail = live_client.get("/api/live/events/" + event["id"])
    assert detail.status_code == 200
    assert detail.json["data"]["camera_name"] == camera["name"]
    downloaded = live_client.get(
        "/api/live/events/{}/clip?download=1".format(event["id"])
    )
    assert downloaded.status_code == 200
    assert downloaded.data == b"mock-mp4"
    assert "attachment" in downloaded.headers["Content-Disposition"]

    reviewed = live_client.patch(
        "/api/live/events/{}/review".format(event["id"]),
        json={"reviewed": True},
    )
    assert reviewed.status_code == 200
    assert reviewed.json["data"]["reviewed"] is True
    assert live_client.get("/api/live/events?status=not-valid").status_code == 400


def test_camera_events_and_artifacts_are_isolated_between_users(
    live_app,
    live_client,
):
    camera = _create_camera(live_app)
    event = _create_event(live_app, camera)
    evidence_path = camera_service.live_storage_relpath(
        camera,
        "events",
        camera["id"],
        "evidence.jpg",
    )
    clip_path = camera_service.live_storage_relpath(
        camera,
        "events",
        camera["id"],
        "clip.mp4",
    )
    saved_evidence = resolve_storage_path(live_app.config["STORAGE_DIR"], evidence_path)
    saved_clip = resolve_storage_path(live_app.config["STORAGE_DIR"], clip_path)
    os.makedirs(os.path.dirname(saved_evidence), exist_ok=True)
    Path(saved_evidence).write_bytes(b"evidence")
    Path(saved_clip).write_bytes(b"clip")
    camera_service.update_live_event(
        event["id"],
        live_app,
        evidence_relpath=evidence_path,
        clip_relpath=clip_path,
    )

    other_user = auth_service.register_user(
        "another-live-user",
        "another-live-user@example.test",
        "Secure second live 42!",
        live_app,
    )
    other_client = live_app.test_client()
    other_client.get("/login")
    with other_client.session_transaction() as session:
        token = session["_csrf_token"]
    response = other_client.post(
        "/login",
        data={
            "email": other_user["email"],
            "password": "Secure second live 42!",
            "csrf_token": token,
        },
    )
    assert response.status_code == 302
    other_client.get("/dashboard")
    with other_client.session_transaction() as session:
        other_client.environ_base["HTTP_X_CSRF_TOKEN"] = session["_csrf_token"]

    forbidden_paths = (
        "/api/cameras/" + camera["id"],
        "/api/live/cameras/{}/status".format(camera["id"]),
        "/api/live/cameras/{}/stream.mjpg".format(camera["id"]),
        "/api/live/events?camera_id=" + camera["id"],
        "/api/live/events/" + event["id"],
        "/api/live/events/{}/thumbnail".format(event["id"]),
        "/api/live/events/{}/clip".format(event["id"]),
    )
    for path in forbidden_paths:
        assert other_client.get(path).status_code == 404
    assert other_client.patch(
        "/api/live/events/{}/review".format(event["id"]),
        json={"reviewed": True},
    ).status_code == 404
    assert other_client.delete("/api/cameras/" + camera["id"]).status_code == 404
    assert other_client.get("/api/cameras").json["data"]["cameras"] == []

    assert live_client.get("/api/live/events/" + event["id"]).status_code == 200
    assert live_client.get("/api/live/events/{}/clip".format(event["id"])).data == b"clip"
    assert camera_service.get_camera(camera["id"], live_app) is not None


def test_camera_deletion_removes_event_rows_and_live_artifacts(live_app, live_client):
    camera = _create_camera(live_app)
    event = _create_event(live_app, camera)
    event_dir = Path(
        resolve_storage_path(
            live_app.config["STORAGE_DIR"],
            camera_service.live_storage_relpath(
                camera,
                "events",
                camera["id"],
            ),
        )
    )
    event_dir.mkdir(parents=True)
    (event_dir / "evidence.jpg").write_bytes(b"evidence")

    response = live_client.delete("/api/cameras/" + camera["id"])
    assert response.status_code == 200
    assert camera_service.get_camera(camera["id"], live_app) is None
    assert camera_service.get_live_event(event["id"], live_app) is None
    assert not event_dir.exists()


def test_event_recording_creates_playable_video_only_clip(live_app):
    live_app.config["LIVE_RECORDING_FPS"] = 2
    camera = _create_camera(
        live_app,
        recording_mode="events",
        pre_event_seconds=0,
        post_event_seconds=0,
    )
    event = _create_event(live_app, camera)
    manager = live_app.extensions["live_monitor_manager"]
    runtime = live_monitor_service.CameraRuntime(manager, camera)
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    runtime._record_frame(frame, 10.0)
    runtime.begin_event_recording(event["id"])
    if runtime.event_writer is None:
        pytest.skip("OpenCV MP4 encoding is unavailable")
    runtime._record_frame(frame, 10.5)
    runtime.stop_event_recording()

    updated = camera_service.get_live_event(event["id"], live_app)
    assert updated["clip_relpath"]
    clip_path = resolve_storage_path(
        live_app.config["STORAGE_DIR"],
        updated["clip_relpath"],
    )
    capture = cv2.VideoCapture(clip_path)
    try:
        assert capture.isOpened()
        has_frame, decoded = capture.read()
        assert has_frame
        assert decoded.shape[:2] == (120, 160)
    finally:
        capture.release()


def test_live_event_state_uses_persistence_and_ends_on_hysteresis(live_app):
    camera = _create_camera(live_app)
    manager = live_app.extensions["live_monitor_manager"]
    manager.create_live_xai = lambda *_args: None
    runtime = live_monitor_service.CameraRuntime(manager, camera)
    frames = tuple(
        np.zeros((112, 112, 3), dtype=np.uint8)
        for _ in range(16)
    )
    sample = {
        "frames": frames,
        "timestamp": "2025-01-01T10:00:00.000+00:00",
        "monotonic": time.monotonic(),
        "evidence_frame": np.zeros((120, 160, 3), dtype=np.uint8),
    }
    feature = np.ones(4096, dtype=np.float32)

    runtime.consume_score(0.8, sample["timestamp"], sample, feature)
    assert runtime.active_event_id is None
    runtime.consume_score(0.8, sample["timestamp"], sample, feature)
    event_id = runtime.active_event_id
    assert event_id is not None
    assert camera_service.get_live_event(event_id, live_app)["status"] == "active"

    runtime.consume_score(0.8, sample["timestamp"], sample, feature)
    events = camera_service.list_live_events(live_app, camera_id=camera["id"])
    assert len(events) == 1
    assert events[0]["maximum_score"] == pytest.approx(0.8)

    runtime.consume_score(0.0, sample["timestamp"], sample, feature)
    runtime.consume_score(0.0, sample["timestamp"], sample, feature)
    closed = camera_service.get_live_event(event_id, live_app)
    assert closed["status"] == "closed"
    assert closed["end_at"] == sample["timestamp"]


def test_disconnect_marks_active_event_interrupted(live_app):
    camera = _create_camera(live_app)
    manager = live_app.extensions["live_monitor_manager"]
    manager.create_live_xai = lambda *_args: None
    runtime = live_monitor_service.CameraRuntime(manager, camera)
    frame = np.zeros((112, 112, 3), dtype=np.uint8)
    sample = {
        "frames": tuple(frame for _ in range(16)),
        "timestamp": "2025-01-01T10:00:00.000+00:00",
        "monotonic": time.monotonic(),
        "evidence_frame": frame,
    }
    feature = np.ones(4096, dtype=np.float32)
    runtime.consume_score(0.8, sample["timestamp"], sample, feature)
    runtime.consume_score(0.8, sample["timestamp"], sample, feature)
    event_id = runtime.active_event_id

    runtime._interrupt_active_event()

    event = camera_service.get_live_event(event_id, live_app)
    assert event["status"] == "interrupted"
    assert event["end_at"]


def test_live_gradcam_receives_a_stacked_rgb_clip(live_app, monkeypatch):
    camera = _create_camera(live_app)
    manager = live_app.extensions["live_monitor_manager"]
    manager.config["LIVE_XAI_ENABLED"] = True
    manager.models = (object(), object())
    frame = np.zeros((112, 112, 3), dtype=np.uint8)
    frames = tuple(frame.copy() for _ in range(16))
    expected_gradient = np.ones(4096, dtype=np.float32)
    monkeypatch.setattr(
        live_monitor_service.explainability,
        "feature_gradient_for_live_descriptor",
        lambda _feature, _detector: expected_gradient,
    )

    def fake_overlay(_c3d, clip, gradient, frame_rgb):
        assert clip.shape == (16, 112, 112, 3)
        assert tuple(frame_rgb.shape) == (112, 112, 3)
        assert tuple(gradient.shape) == (4096,)
        return np.zeros((112, 112, 3), dtype=np.uint8)

    monkeypatch.setattr(
        live_monitor_service.explainability,
        "make_gradcam_overlay",
        fake_overlay,
    )
    relative = manager.create_live_xai(
        camera,
        camera_service.live_storage_relpath(
            camera,
            "events",
            camera["id"],
            "test-event",
        ),
        frames,
        np.ones(4096, dtype=np.float32),
    )
    assert relative.endswith("/gradcam.jpg")
    saved = resolve_storage_path(live_app.config["STORAGE_DIR"], relative)
    assert cv2.imread(saved) is not None


def test_camera_sample_queue_is_bounded_and_discards_stale_sample(live_app):
    camera = _create_camera(live_app)
    manager = live_app.extensions["live_monitor_manager"]
    runtime = live_monitor_service.CameraRuntime(manager, camera)
    runtime.offer_sample({"id": 1})
    runtime.offer_sample({"id": 2})
    assert runtime.sample_queue.qsize() == 1
    assert runtime.dropped_frames == 1
    assert runtime.take_sample() == {"id": 2}


def test_persistence_history_is_bounded_during_alert_cooldown(live_app):
    camera = _create_camera(live_app, cooldown_seconds=3600)
    manager = live_app.extensions["live_monitor_manager"]
    runtime = live_monitor_service.CameraRuntime(manager, camera)
    runtime.last_event_monotonic = time.monotonic()
    frame = np.zeros((112, 112, 3), dtype=np.uint8)
    sample = {
        "frames": tuple(frame for _ in range(16)),
        "timestamp": "2025-01-01T10:00:00.000+00:00",
        "monotonic": time.monotonic(),
        "evidence_frame": frame,
    }
    feature = np.ones(4096, dtype=np.float32)
    for _ in range(100):
        runtime.consume_score(0.8, sample["timestamp"], sample, feature)
    assert runtime.active_event_id is None
    assert runtime.pending_scores.maxlen == camera["persistence_frames"]
    assert len(runtime.pending_scores) == camera["persistence_frames"]


class _FakeCapture:
    def __init__(self):
        self.released = threading.Event()
        self.frame = np.zeros((120, 160, 3), dtype=np.uint8)

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.005)
        if self.released.is_set():
            return False, None
        return True, self.frame.copy()

    def set(self, *_args):
        return True

    def release(self):
        self.released.set()


def test_two_camera_workers_run_independently_and_shutdown_cleanly(
    live_app,
    live_client,
    monkeypatch,
):
    manager = live_app.extensions["live_monitor_manager"]
    live_app.config["CAMERA_CAPTURE_FACTORY"] = lambda *_args: _FakeCapture()
    monkeypatch.setattr(
        live_monitor_service,
        "extract_live_clip_feature",
        lambda *_args: np.ones(4096, dtype=np.float32),
    )
    monkeypatch.setattr(
        live_monitor_service,
        "score_live_feature",
        lambda *_args: 0.01,
    )
    manager._get_models = lambda: (object(), object())
    first = _create_camera(live_app, "Camera one", threshold=0.9)
    second = _create_camera(live_app, "Camera two", threshold=0.9)
    third = _create_camera(live_app, "Camera three", threshold=0.9)

    try:
        manager.start_camera(first["id"])
        manager.start_camera(second["id"])
        with pytest.raises(live_monitor_service.CameraCapacityError):
            manager.start_camera(third["id"])

        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            first_status = manager.get_status(first["id"])
            second_status = manager.get_status(second["id"])
            if first_status["processed_clips"] and second_status["processed_clips"]:
                break
            time.sleep(0.02)
        assert first_status["connection_status"] == "running"
        assert second_status["connection_status"] == "running"
        assert first_status["processed_clips"] > 0
        assert second_status["processed_clips"] > 0

        first_session = manager.sessions[first["id"]]
        deleted = live_client.delete("/api/cameras/" + first["id"])
        assert deleted.status_code == 200
        assert first_session.status == "stopped"
        assert not first_session.worker_thread.is_alive()
        assert manager.get_status(second["id"])["connection_status"] == "running"
    finally:
        manager.shutdown()


def test_one_camera_failure_does_not_stop_another(live_app, monkeypatch):
    manager = live_app.extensions["live_monitor_manager"]

    class UnavailableCapture(_FakeCapture):
        def isOpened(self):
            return False

    live_app.config["CAMERA_CAPTURE_FACTORY"] = (
        lambda source, _config: (
            UnavailableCapture()
            if source == "rtsp://192.0.2.11/stream"
            else _FakeCapture()
        )
    )
    monkeypatch.setattr(
        live_monitor_service,
        "extract_live_clip_feature",
        lambda *_args: np.ones(4096, dtype=np.float32),
    )
    monkeypatch.setattr(
        live_monitor_service,
        "score_live_feature",
        lambda *_args: 0.01,
    )
    manager._get_models = lambda: (object(), object())
    unavailable = _create_camera(
        live_app,
        "Unavailable",
        "rtsp://192.0.2.11/stream",
        threshold=0.9,
    )
    healthy = _create_camera(live_app, "Healthy", threshold=0.9)
    try:
        manager.start_camera(unavailable["id"])
        manager.start_camera(healthy["id"])
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            healthy_status = manager.get_status(healthy["id"])
            if healthy_status["processed_clips"]:
                break
            time.sleep(0.02)
        assert manager.get_status(unavailable["id"])["connection_status"] == "reconnecting"
        assert healthy_status["connection_status"] == "running"
        assert healthy_status["processed_clips"] > 0
    finally:
        manager.shutdown()


def test_live_c3d_and_detector_accept_single_rolling_descriptor(monkeypatch):
    class FakeC3D(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, batch):
            assert tuple(batch.shape) == (1, 3, 16, 112, 112)
            return torch.ones((1, 4096), device=batch.device) * self.weight

    class FakeDetector(torch.nn.Module):
        def forward(self, features):
            assert tuple(features.shape) == (1, 1, 4096)
            return torch.full((1, 1, 1), 0.2, device=features.device)

    monkeypatch.setattr(
        inference,
        "build_transforms",
        lambda _mode: lambda clip: clip.permute(3, 0, 1, 2).float(),
    )
    monkeypatch.setattr(inference, "DEVICE", torch.device("cpu"))
    frames = np.zeros((16, 112, 112, 3), dtype=np.uint8)
    feature = inference.extract_live_clip_feature(frames, FakeC3D())
    assert feature.shape == (4096,)
    assert np.isfinite(feature).all()
    assert inference.score_live_feature(feature, FakeDetector()) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="16 RGB frames"):
        inference.extract_live_clip_feature(frames[:15], FakeC3D())
