import logging
import math
import os
import queue
import threading
import time
import uuid
import atexit
import weakref
from collections import deque
from datetime import datetime, timezone

import cv2
import numpy as np
import torch

from backend import explainability
from backend.inference import (
    extract_live_clip_feature,
    score_live_feature,
)
from backend.services import camera_service, model_service
from backend.utils.file_utils import resolve_storage_path


logger = logging.getLogger(__name__)
_CAMERA_STATES = {"starting", "running", "reconnecting", "stopping", "stopped", "failed"}
_MANAGERS = weakref.WeakSet()
_EXIT_HOOK_REGISTERED = False


def _shutdown_managers():
    for manager in list(_MANAGERS):
        manager.shutdown()


class LiveMonitoringError(RuntimeError):
    pass


class CameraCapacityError(LiveMonitoringError):
    pass


def open_camera_capture(source, config):
    camera_service.validate_camera_source(source, config)
    if isinstance(source, str) and source.isdecimal():
        source = int(source)
    if isinstance(source, int):
        capture = cv2.VideoCapture(source)
    else:
        capture = cv2.VideoCapture()
        timeout_options = []
        open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        read_timeout = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        if open_timeout is not None:
            timeout_options.extend(
                [open_timeout, int(config["LIVE_CAMERA_OPEN_TIMEOUT_MS"])]
            )
        if read_timeout is not None:
            timeout_options.extend(
                [read_timeout, int(config["LIVE_CAMERA_READ_TIMEOUT_MS"])]
            )
        try:
            opened = capture.open(
                source,
                cv2.CAP_FFMPEG,
                timeout_options,
            )
        except (TypeError, cv2.error):
            capture.release()
            capture = cv2.VideoCapture(source)
        else:
            if not opened:
                capture.release()
                return cv2.VideoCapture(source)
    if capture.isOpened():
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def test_camera_connection(camera, config, capture_factory=None):
    camera_service.validate_camera_source(camera["source"], config)
    factory = capture_factory or config.get("CAMERA_CAPTURE_FACTORY") or open_camera_capture
    capture = None
    try:
        capture = factory(camera["source"], config)
        if not capture.isOpened():
            return {"connected": False, "message": "Camera could not be opened"}
        has_frame, frame = capture.read()
        if not has_frame or frame is None or frame.ndim != 3:
            return {"connected": False, "message": "Camera opened but returned no frame"}
        return {
            "connected": True,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "message": "Camera connection succeeded",
        }
    except Exception:
        return {"connected": False, "message": "Camera connection failed"}
    finally:
        if capture is not None:
            capture.release()


class CameraRuntime:
    def __init__(self, manager, camera):
        self.manager = manager
        self.camera = camera
        self.camera_id = camera["id"]
        self.lock = threading.RLock()
        self.processing_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.sample_queue = queue.Queue(maxsize=1)
        self.frame_buffer = deque(maxlen=16)
        self.record_buffer = deque(
            maxlen=max(
                1,
                int(
                    math.ceil(
                        camera["pre_event_seconds"]
                        * manager.config["LIVE_RECORDING_FPS"]
                    )
                ),
            )
        )
        self.feature_history = deque(
            maxlen=int(manager.config["LIVE_FEATURE_WINDOW"])
        )
        self.score_history = deque(
            maxlen=int(manager.config["LIVE_SCORE_SMOOTHING_WINDOW"])
        )
        self.processing_times = deque(maxlen=30)
        self.status = "starting"
        self.anomaly_status = "normal"
        self.processing_status = "warming_up"
        self.current_score = None
        self.last_score_at = None
        self.last_alert_at = None
        self.last_error = None
        self.inference_latency_ms = None
        self.processing_delay_ms = None
        self.captured_frames = 0
        self.processed_clips = 0
        self.dropped_frames = 0
        self.inference_errors = 0
        self.above_count = 0
        self.below_count = 0
        self.pending_start_at = None
        self.pending_scores = deque(maxlen=int(camera["persistence_frames"]))
        self.active_event_id = None
        self.event_score_count = 0
        self.event_score_sum = 0.0
        self.event_maximum_score = 0.0
        self.event_start_monotonic = None
        self.last_event_monotonic = 0.0
        self.last_preview_at = 0.0
        self.last_record_at = 0.0
        self.preview_sequence = 0
        self.preview_jpeg = None
        self.preview_condition = threading.Condition(self.lock)
        self.event_writer = None
        self.event_writer_id = None
        self.event_writer_path = None
        self.event_post_deadline = None
        self.continuous_writer = None
        self.continuous_writer_path = None
        self.continuous_segment_started = None
        self.worker_thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture-{}".format(self.camera_id[:8]),
            daemon=True,
        )

    @property
    def running(self):
        return self.worker_thread.is_alive() and self.status not in (
            "stopped",
            "failed",
        )

    def start(self):
        self.worker_thread.start()

    def stop(self, timeout=8.0):
        with self.lock:
            if self.status == "stopped":
                return
            self.status = "stopping"
        self.stop_event.set()
        self.manager.wake_scheduler()
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=timeout)
        if self.worker_thread.is_alive():
            raise LiveMonitoringError(
                "Camera worker did not stop before the timeout"
            )
        if not self.processing_lock.acquire(timeout=timeout):
            raise LiveMonitoringError(
                "Camera inference did not stop before the timeout"
            )
        try:
            while True:
                try:
                    self.sample_queue.get_nowait()
                except queue.Empty:
                    break
            if self.active_event_id is not None:
                self._finish_event(_utc_now(), time.monotonic())
        finally:
            self.processing_lock.release()
        with self.lock:
            self.status = "stopped"
            self.anomaly_status = "normal"
            self.processing_status = "stopped"
            self.preview_condition.notify_all()

    def offer_sample(self, sample):
        try:
            self.sample_queue.put_nowait(sample)
        except queue.Full:
            try:
                self.sample_queue.get_nowait()
            except queue.Empty:
                pass
            with self.lock:
                self.dropped_frames += 1
            self.sample_queue.put_nowait(sample)
        self.manager.wake_scheduler()

    def take_sample(self):
        try:
            return self.sample_queue.get_nowait()
        except queue.Empty:
            return None

    def wait_for_preview(self, previous_sequence, timeout=5.0):
        deadline = time.monotonic() + timeout
        with self.preview_condition:
            while (
                self.preview_sequence <= previous_sequence
                and not self.stop_event.is_set()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None, previous_sequence
                self.preview_condition.wait(remaining)
            return self.preview_jpeg, self.preview_sequence

    def status_snapshot(self):
        with self.lock:
            processing_fps = 0.0
            if len(self.processing_times) > 1:
                elapsed = self.processing_times[-1] - self.processing_times[0]
                if elapsed > 0:
                    processing_fps = (len(self.processing_times) - 1) / elapsed
            return {
                "camera_id": self.camera_id,
                "camera_name": self.camera["name"],
                "location": self.camera["location"],
                "connection_status": self.status,
                "anomaly_status": self.anomaly_status,
                "processing_status": self.processing_status,
                "current_score": self.current_score,
                "threshold": self.camera["threshold"],
                "last_detection_at": self.last_score_at,
                "last_alert_at": self.last_alert_at,
                "processing_fps": round(processing_fps, 3),
                "inference_latency_ms": self.inference_latency_ms,
                "processing_delay_ms": self.processing_delay_ms,
                "dropped_frames": self.dropped_frames,
                "queue_size": self.sample_queue.qsize(),
                "captured_frames": self.captured_frames,
                "processed_clips": self.processed_clips,
                "inference_errors": self.inference_errors,
                "alerts_enabled": self.camera["alerts_enabled"],
                "recording_mode": self.camera["recording_mode"],
                "recording": bool(
                    self.event_writer is not None
                    or self.continuous_writer is not None
                ),
                "active_event_id": self.active_event_id,
                "error": self.last_error,
            }

    def _capture_loop(self):
        capture_factory = (
            self.manager.config.get("CAMERA_CAPTURE_FACTORY")
            or open_camera_capture
        )
        failures = 0
        try:
            while not self.stop_event.is_set():
                capture = None
                try:
                    capture = capture_factory(
                        self.camera["source"],
                        self.manager.config,
                    )
                    if not capture.isOpened():
                        failures += 1
                        self._set_connection_state("reconnecting")
                        self._release_capture(capture)
                        if failures >= 10:
                            self._set_processing_error(
                                "Camera is unavailable; retrying connection"
                            )
                        self.stop_event.wait(min(0.5 * (2 ** min(failures, 4)), 8.0))
                        continue

                    failures = 0
                    self._set_connection_state("running")
                    last_sample = 0.0
                    while not self.stop_event.is_set():
                        has_frame, frame = capture.read()
                        if not has_frame or frame is None:
                            self._set_connection_state("reconnecting")
                            break
                        if frame.ndim != 3 or frame.shape[2] != 3:
                            self._set_connection_state("failed")
                            self._set_processing_error(
                                "Camera returned an unsupported frame"
                            )
                            self._interrupt_active_event()
                            return
                        frame = _resize_frame(
                            frame,
                            int(self.manager.config["LIVE_STREAM_MAX_WIDTH"]),
                            int(self.manager.config["LIVE_STREAM_MAX_HEIGHT"]),
                        )
                        now = time.monotonic()
                        with self.lock:
                            self.captured_frames += 1
                            self.frame_buffer.append(frame.copy())
                            self._record_frame(frame, now)
                            self._update_preview(frame, now)
                            sampling_period = 1.0 / self.camera["sampling_fps"]
                            if (
                                len(self.frame_buffer) == self.frame_buffer.maxlen
                                and now - last_sample >= sampling_period
                            ):
                                rgb_frames = tuple(
                                    cv2.cvtColor(item, cv2.COLOR_BGR2RGB)
                                    for item in self.frame_buffer
                                )
                                sample = {
                                    "frames": rgb_frames,
                                    "timestamp": _utc_now(),
                                    "monotonic": now,
                                    "evidence_frame": frame.copy(),
                                }
                                last_sample = now
                                self.offer_sample(sample)
                    self._interrupt_active_event()
                    self._close_recorders()
                    if not self.stop_event.is_set():
                        failures += 1
                        self.stop_event.wait(min(0.25 * (2 ** min(failures, 5)), 8.0))
                except Exception:
                    failures += 1
                    self._set_connection_state("reconnecting")
                    self._set_processing_error(
                        "Camera capture failed; retrying connection"
                    )
                    self._interrupt_active_event()
                    logger.warning(
                        "Camera capture failed for camera_id=%s",
                        self.camera_id,
                    )
                    if capture is not None:
                        self._release_capture(capture)
                    self.stop_event.wait(min(0.5 * (2 ** min(failures, 4)), 8.0))
                finally:
                    if capture is not None:
                        self._release_capture(capture)
            self._close_recorders()
        finally:
            with self.lock:
                if self.status != "failed":
                    self.status = "stopped"
                self.preview_condition.notify_all()

    def _set_connection_state(self, value):
        with self.lock:
            if self.status not in ("stopping", "stopped", "failed"):
                self.status = value
                if value == "running":
                    self.last_error = None

    def _set_processing_error(self, message):
        with self.lock:
            self.last_error = message
            self.processing_status = "error"

    def _record_frame(self, frame, now):
        interval = 1.0 / float(self.manager.config["LIVE_RECORDING_FPS"])
        if now - self.last_record_at < interval:
            return
        self.last_record_at = now
        stored = frame.copy()
        self.record_buffer.append((now, stored))

        if self.camera["recording_mode"] == "continuous":
            self._write_continuous_frame(stored, now)
        if self.event_writer is not None:
            if (
                self.event_post_deadline is not None
                and now >= self.event_post_deadline
            ):
                self._close_event_writer()
            elif self.event_writer is not None:
                self.event_writer.write(stored)

    def _update_preview(self, frame, now):
        interval = 1.0 / float(self.manager.config["LIVE_PREVIEW_FPS"])
        if now - self.last_preview_at < interval:
            return
        self.last_preview_at = now
        encoded, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 78],
        )
        if not encoded:
            return
        self.preview_jpeg = buffer.tobytes()
        self.preview_sequence += 1
        self.preview_condition.notify_all()

    def begin_event_recording(self, event_id):
        if self.camera["recording_mode"] == "off":
            return
        with self.lock:
            if self.event_writer is not None:
                return
            relative = camera_service.live_storage_relpath(
                self.camera,
                "events",
                self.camera_id,
                event_id,
                "clip.mp4",
            )
            path = resolve_storage_path(
                self.manager.config["STORAGE_DIR"],
                relative,
            )
            os.makedirs(os.path.dirname(path), exist_ok=True)
            previous = [entry[1] for entry in self.record_buffer]
            self.event_writer = _create_video_writer(
                path,
                previous[-1] if previous else None,
                float(self.manager.config["LIVE_RECORDING_FPS"]),
            )
            if self.event_writer is None:
                return
            for frame in previous:
                self.event_writer.write(frame)
            self.event_writer_id = event_id
            self.event_writer_path = relative
            self.event_post_deadline = None

    def end_event_recording(self, post_event_seconds):
        with self.lock:
            if self.event_writer is None:
                return
            self.event_post_deadline = time.monotonic() + float(post_event_seconds)
            if post_event_seconds <= 0:
                self._close_event_writer()

    def stop_event_recording(self):
        with self.lock:
            self._close_event_writer()

    def _close_event_writer(self):
        writer = self.event_writer
        event_id = self.event_writer_id
        relative = self.event_writer_path
        self.event_writer = None
        self.event_writer_id = None
        self.event_writer_path = None
        self.event_post_deadline = None
        if writer is not None:
            writer.release()
            path = resolve_storage_path(self.manager.config["STORAGE_DIR"], relative)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                self.manager.on_event_clip_closed(event_id, relative)
            else:
                logger.warning(
                    "Live event clip was empty for camera_id=%s event_id=%s",
                    self.camera_id,
                    event_id,
                )

    def _write_continuous_frame(self, frame, now):
        segment_seconds = float(
            self.manager.config["LIVE_CONTINUOUS_SEGMENT_SECONDS"]
        )
        if (
            self.continuous_writer is not None
            and now - self.continuous_segment_started >= segment_seconds
        ):
            self.continuous_writer.release()
            self.continuous_writer = None
        if self.continuous_writer is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            relative = camera_service.live_storage_relpath(
                self.camera,
                "recordings",
                self.camera_id,
                timestamp + ".mp4",
            )
            path = resolve_storage_path(self.manager.config["STORAGE_DIR"], relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.continuous_writer = _create_video_writer(
                path,
                frame,
                float(self.manager.config["LIVE_RECORDING_FPS"]),
            )
            self.continuous_segment_started = now
            self.continuous_writer_path = path
            self._prune_continuous_segments(path)
        if self.continuous_writer is not None:
            self.continuous_writer.write(frame)

    def _prune_continuous_segments(self, current_path):
        maximum = int(self.manager.config["LIVE_CONTINUOUS_MAX_SEGMENTS"])
        directory = os.path.dirname(current_path)
        paths = sorted(
            (
                os.path.join(directory, name)
                for name in os.listdir(directory)
                if name.lower().endswith(".mp4")
            ),
            key=os.path.getmtime,
        )
        removable = [
            path
            for path in paths
            if path != current_path
        ][:max(0, len(paths) - maximum)]
        for path in removable:
            try:
                os.remove(path)
            except OSError:
                logger.warning(
                    "Could not prune continuous recording for camera_id=%s",
                    self.camera_id,
                )

    def _close_recorders(self):
        with self.lock:
            self._close_event_writer()
            if self.continuous_writer is not None:
                self.continuous_writer.release()
                self.continuous_writer = None
                self.continuous_writer_path = None

    def _release_capture(self, capture):
        try:
            capture.release()
        except Exception:
            logger.warning(
                "Camera capture release failed for camera_id=%s",
                self.camera_id,
            )

    def add_feature(self, feature):
        with self.lock:
            self.feature_history.append(np.asarray(feature, dtype=np.float32))
            if len(self.feature_history) < self.feature_history.maxlen:
                self.processing_status = "warming_up"
                return None
            return np.mean(np.stack(tuple(self.feature_history)), axis=0)

    def consume_score(self, score, timestamp, sample, feature_mean):
        now = time.monotonic()
        with self.lock:
            self.score_history.append(float(score))
            smoothed = float(np.mean(self.score_history))
            self.current_score = smoothed
            self.last_score_at = timestamp
            self.processing_status = "ready"
            self.last_error = None
            self.processed_clips += 1
            self.processing_times.append(now)
            self.processing_delay_ms = round(
                (now - sample["monotonic"]) * 1000.0,
                1,
            )
            threshold = float(self.camera["threshold"])
            exit_threshold = max(0.0, threshold - 0.005)
            if self.active_event_id is None:
                if smoothed >= threshold:
                    self.above_count += 1
                    self.pending_scores.append(smoothed)
                    if self.pending_start_at is None:
                        self.pending_start_at = timestamp
                    self.anomaly_status = (
                        "anomaly"
                        if self.above_count >= self.camera["persistence_frames"]
                        else "suspicious"
                    )
                    if (
                        self.above_count >= self.camera["persistence_frames"]
                        and now - self.last_event_monotonic
                        >= self.camera["cooldown_seconds"]
                    ):
                        self._start_event(
                            smoothed,
                            timestamp,
                            self.pending_start_at,
                            sample,
                            feature_mean,
                        )
                else:
                    self.above_count = 0
                    self.pending_start_at = None
                    self.pending_scores.clear()
                    self.anomaly_status = "normal"
            elif smoothed >= exit_threshold:
                self.below_count = 0
                self.anomaly_status = "anomaly"
                self.event_score_count += 1
                self.event_score_sum += smoothed
                self.event_maximum_score = max(self.event_maximum_score, smoothed)
                self._persist_event_scores()
            else:
                self.below_count += 1
                self.anomaly_status = (
                    "suspicious"
                    if self.below_count < self.camera["persistence_frames"]
                    else "normal"
                )
                if self.below_count >= self.camera["persistence_frames"]:
                    self._finish_event(timestamp, now)
            return smoothed

    def _start_event(self, score, detected_at, start_at, sample, feature_mean):
        event_id = str(uuid.uuid4())
        event_directory = camera_service.live_storage_relpath(
            self.camera,
            "events",
            self.camera_id,
            event_id,
        )
        directory_path = resolve_storage_path(
            self.manager.config["STORAGE_DIR"],
            event_directory,
        )
        os.makedirs(directory_path, exist_ok=True)
        evidence_relative = event_directory + "/evidence.jpg"
        evidence_path = resolve_storage_path(
            self.manager.config["STORAGE_DIR"],
            evidence_relative,
        )
        if not cv2.imwrite(evidence_path, sample["evidence_frame"]):
            logger.warning(
                "Could not write live evidence for camera_id=%s",
                self.camera_id,
            )
            evidence_relative = None

        xai_relative = self.manager.create_live_xai(
            self.camera,
            event_directory,
            sample["frames"],
            feature_mean,
        )
        scores = self.pending_scores or [float(score)]
        self.event_score_count = len(scores)
        self.event_score_sum = float(sum(scores))
        self.event_maximum_score = float(max(scores))
        event = camera_service.create_live_event(
            self.camera,
            {
                "detected_at": detected_at,
                "start_at": start_at,
                "maximum_score": self.event_maximum_score,
                "average_score": self.event_score_sum / self.event_score_count,
                "threshold": self.camera["threshold"],
                "severity": camera_service.severity_for_score(
                    self.event_maximum_score,
                    self.camera["threshold"],
                ),
                "evidence_relpath": evidence_relative,
                "xai_relpath": xai_relative,
                "status": "active",
            },
            self.manager.app,
            event_id=event_id,
        )
        self.active_event_id = event_id
        self.event_start_monotonic = time.monotonic()
        self.last_event_monotonic = self.event_start_monotonic
        self.last_alert_at = detected_at
        self.below_count = 0
        self.above_count = 0
        self.pending_start_at = None
        self.pending_scores.clear()
        self.manager.register_event(event)
        self.begin_event_recording(event_id)

    def _persist_event_scores(self):
        if self.active_event_id is None or self.event_score_count == 0:
            return
        camera_service.update_live_event(
            self.active_event_id,
            self.manager.app,
            maximum_score=self.event_maximum_score,
            average_score=self.event_score_sum / self.event_score_count,
            severity=camera_service.severity_for_score(
                self.event_maximum_score,
                self.camera["threshold"],
            ),
        )

    def _interrupt_active_event(self):
        with self.lock:
            if self.active_event_id is not None:
                self._finish_event(
                    _utc_now(),
                    time.monotonic(),
                    status="interrupted",
                )

    def _finish_event(self, timestamp, monotonic_now, status="closed"):
        if self.active_event_id is None:
            return
        event_id = self.active_event_id
        self._persist_event_scores()
        camera_service.update_live_event(
            event_id,
            self.manager.app,
            end_at=timestamp,
            status=status,
        )
        self.end_event_recording(self.camera["post_event_seconds"])
        self.active_event_id = None
        self.event_start_monotonic = None
        self.event_score_count = 0
        self.event_score_sum = 0.0
        self.event_maximum_score = 0.0
        self.above_count = 0
        self.below_count = 0
        self.pending_start_at = None
        self.pending_scores.clear()
        self.last_event_monotonic = monotonic_now


class LiveMonitorManager:
    def __init__(self, app):
        self.app = app
        self.config = app.config
        _validate_runtime_config(self.config)
        self.lock = threading.RLock()
        self.wake_event = threading.Event()
        self.shutdown_event = threading.Event()
        self.sessions = {}
        self.models = None
        self.model_error = None
        self.scheduler_thread = None
        global _EXIT_HOOK_REGISTERED
        _MANAGERS.add(self)
        if not _EXIT_HOOK_REGISTERED:
            atexit.register(_shutdown_managers)
            _EXIT_HOOK_REGISTERED = True

    @property
    def max_concurrent_cameras(self):
        return int(self.config["MAX_CONCURRENT_CAMERAS"])

    def start_camera(self, camera_id):
        camera = camera_service.get_camera(camera_id, self.app)
        if camera is None:
            raise LookupError("Camera was not found")
        camera_service.validate_camera_source(camera["source"], self.config)
        if not camera["enabled"]:
            raise LiveMonitoringError("Camera is disabled")
        with self.lock:
            existing = self.sessions.get(camera_id)
            if existing is not None and existing.running:
                return existing.status_snapshot()
            active_count = sum(1 for session in self.sessions.values() if session.running)
            if active_count >= self.max_concurrent_cameras:
                raise CameraCapacityError(
                    "The configured maximum number of concurrent cameras is active"
                )
            self._ensure_scheduler()
            session = CameraRuntime(self, camera)
            self.sessions[camera_id] = session
            session.start()
        self.wake_event.set()
        return session.status_snapshot()

    def stop_camera(self, camera_id):
        with self.lock:
            session = self.sessions.get(camera_id)
        if session is None:
            return {"camera_id": camera_id, "connection_status": "stopped"}
        session.stop()
        if session.active_event_id is not None:
            session._finish_event(_utc_now(), time.monotonic())
        return session.status_snapshot()

    def delete_camera(self, camera_id):
        self.stop_camera(camera_id)
        with self.lock:
            self.sessions.pop(camera_id, None)
        return camera_service.delete_camera(camera_id, self.app)

    def get_status(self, camera_id):
        with self.lock:
            session = self.sessions.get(camera_id)
        if session is None:
            camera = camera_service.get_camera(camera_id, self.app)
            if camera is None:
                return None
            return {
                "camera_id": camera_id,
                "camera_name": camera["name"],
                "location": camera["location"],
                "connection_status": "stopped",
                "anomaly_status": "normal",
                "processing_status": "idle",
                "current_score": None,
                "threshold": camera["threshold"],
                "last_detection_at": None,
                "last_alert_at": None,
                "processing_fps": 0.0,
                "inference_latency_ms": None,
                "processing_delay_ms": None,
                "dropped_frames": 0,
                "queue_size": 0,
                "captured_frames": 0,
                "processed_clips": 0,
                "inference_errors": 0,
                "alerts_enabled": camera["alerts_enabled"],
                "recording_mode": camera["recording_mode"],
                "recording": False,
                "active_event_id": None,
                "error": None,
            }
        return session.status_snapshot()

    def get_preview(self, camera_id):
        with self.lock:
            session = self.sessions.get(camera_id)
        return session

    def shutdown(self):
        self.shutdown_event.set()
        self.wake_event.set()
        with self.lock:
            sessions = list(self.sessions.values())
        for session in sessions:
            try:
                session.stop()
            except LiveMonitoringError:
                logger.warning(
                    "Camera worker did not shut down cleanly for camera_id=%s",
                    session.camera_id,
                )
        if self.scheduler_thread is not None and self.scheduler_thread.is_alive():
            self.scheduler_thread.join(timeout=5.0)

    def wake_scheduler(self):
        self.wake_event.set()

    def _ensure_scheduler(self):
        if self.scheduler_thread is not None and self.scheduler_thread.is_alive():
            return
        self.shutdown_event.clear()
        self.scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            name="live-inference-dispatcher",
            daemon=True,
        )
        self.scheduler_thread.start()

    def _scheduler_loop(self):
        cursor = 0
        while not self.shutdown_event.is_set():
            with self.lock:
                sessions = [
                    session
                    for session in self.sessions.values()
                    if session.running
                ]
            if not sessions:
                self.wake_event.wait(0.25)
                self.wake_event.clear()
                continue
            ordered = sessions[cursor % len(sessions):] + sessions[:cursor % len(sessions)]
            did_work = False
            for session in ordered:
                sample = session.take_sample()
                if sample is None:
                    continue
                did_work = True
                self._process_sample(session, sample)
            cursor += 1
            if not did_work:
                self.wake_event.wait(0.05)
                self.wake_event.clear()

    def _process_sample(self, session, sample):
        if session.stop_event.is_set():
            return
        if not session.processing_lock.acquire(timeout=0):
            with session.lock:
                session.dropped_frames += 1
            return
        started = time.monotonic()
        try:
            if session.stop_event.is_set():
                return
            models = self._get_models()
            feature = extract_live_clip_feature(sample["frames"], models[0])
            feature_mean = session.add_feature(feature)
            if feature_mean is None:
                return
            score = score_live_feature(feature_mean, models[1])
            session.consume_score(score, sample["timestamp"], sample, feature_mean)
        except Exception:
            with session.lock:
                session.inference_errors += 1
                session.processing_status = "error"
                session.last_error = "Live inference failed; retrying with the next sample"
            logger.exception(
                "Live inference failed for camera_id=%s",
                session.camera_id,
            )
        finally:
            elapsed = (time.monotonic() - started) * 1000.0
            with session.lock:
                session.inference_latency_ms = round(elapsed, 1)
            session.processing_lock.release()

    def _get_models(self):
        if self.models is not None:
            return self.models
        if self.model_error is not None:
            raise LiveMonitoringError("The shared anomaly models could not be loaded")
        try:
            self.models = model_service.get_models(self.config)
        except Exception as error:
            self.model_error = error
            logger.exception("Could not load shared live anomaly models")
            raise LiveMonitoringError("The shared anomaly models could not be loaded")
        return self.models

    def register_event(self, event):
        self.wake_event.set()

    def on_event_clip_closed(self, event_id, relative_path):
        if event_id:
            camera_service.update_live_event(
                event_id,
                self.app,
                clip_relpath=relative_path,
            )

    def create_live_xai(self, camera, event_directory, frames, feature_mean):
        if not self.config.get("LIVE_XAI_ENABLED"):
            return None
        try:
            models = self._get_models()
            gradient = explainability.feature_gradient_for_live_descriptor(
                feature_mean,
                models[1],
            )
            clip = np.stack(frames, axis=0)
            overlay = explainability.make_gradcam_overlay(
                models[0],
                clip,
                torch.as_tensor(gradient),
                clip[-1],
            )
            if overlay is None:
                return None
            relative = event_directory + "/gradcam.jpg"
            path = resolve_storage_path(self.config["STORAGE_DIR"], relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not cv2.imwrite(path, overlay):
                raise OSError("Could not save live Grad-CAM evidence")
            return relative
        except Exception:
            logger.warning(
                "Live Grad-CAM was unavailable for camera_id=%s",
                camera["id"],
                exc_info=True,
            )
            return None

    def dashboard_snapshot(self, owner_id=None):
        cameras = camera_service.list_cameras(self.app, owner_id=owner_id)
        statuses = {
            camera["id"]: self.get_status(camera["id"])
            for camera in cameras
        }
        event_summary = camera_service.live_event_summary(
            self.app,
            owner_id=owner_id,
        )
        active = [
            status
            for status in statuses.values()
            if status["connection_status"] == "running"
        ]
        anomalies = [
            status
            for status in statuses.values()
            if status["anomaly_status"] == "anomaly"
        ]
        return {
            "cameras": cameras,
            "statuses": statuses,
            "active_cameras": len(active),
            "anomaly_cameras": len(anomalies),
            "events_today": event_summary["events_today"],
            "events_by_camera": event_summary["events_by_camera"],
            "max_concurrent_cameras": self.max_concurrent_cameras,
        }


def _resize_frame(frame, maximum_width, maximum_height):
    height, width = frame.shape[:2]
    if width <= maximum_width and height <= maximum_height:
        return frame
    scale = min(maximum_width / float(width), maximum_height / float(height), 1.0)
    target_width = max(1, int(width * scale))
    target_height = max(1, int(height * scale))
    return cv2.resize(
        frame,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )


def _create_video_writer(path, frame, fps):
    if frame is None:
        return None
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return None
    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        return None
    return writer


def _validate_runtime_config(config):
    ranges = (
        ("MAX_CONCURRENT_CAMERAS", 1, 16, int),
        ("LIVE_FEATURE_WINDOW", 1, 64, int),
        ("LIVE_SCORE_SMOOTHING_WINDOW", 1, 31, int),
        ("LIVE_RECORDING_FPS", 1, 30, float),
        ("LIVE_PREVIEW_FPS", 0.1, 30, float),
        ("LIVE_CONTINUOUS_SEGMENT_SECONDS", 1, 86400, float),
        ("LIVE_CONTINUOUS_MAX_SEGMENTS", 1, 100, int),
        ("LIVE_STREAM_MAX_WIDTH", 112, 1280, int),
        ("LIVE_STREAM_MAX_HEIGHT", 112, 720, int),
        ("LIVE_CAMERA_OPEN_TIMEOUT_MS", 100, 60000, int),
        ("LIVE_CAMERA_READ_TIMEOUT_MS", 100, 60000, int),
    )
    for key, minimum, maximum, converter in ranges:
        try:
            value = converter(config[key])
        except (KeyError, TypeError, ValueError) as error:
            raise LiveMonitoringError(
                "Invalid live-monitoring configuration: {}".format(key)
            ) from error
        if not math.isfinite(float(value)) or value < minimum or value > maximum:
            raise LiveMonitoringError(
                "Invalid live-monitoring configuration: {}".format(key)
            )


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
