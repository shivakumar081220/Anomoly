import io
import secrets
import threading
import time
from collections import deque

import cv2
import numpy as np

from backend.core.inference import load_models
from backend.inference import extract_live_clip_feature, score_live_feature


_sessions = {}
_lock = threading.Lock()


def create_session():
    token = secrets.token_urlsafe(24)
    with _lock:
        _sessions[token] = {
            "frames": deque(maxlen=16),
            "preview": None,
            "status": "waiting",
            "score": None,
            "updated_at": None,
            "models": None,
            "error": None,
        }
    return token


def add_frame(token, jpeg_bytes):
    with _lock:
        session = _sessions.get(token)
    if session is None:
        raise LookupError("Live detection session not found")
    image = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid camera frame")
    image = cv2.resize(image, (320, 240))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with _lock:
        session["frames"].append(rgb)
        session["preview"] = jpeg_bytes
        session["updated_at"] = time.time()

    if len(session["frames"]) < 16:
        session["status"] = "warming_up"
        return status(token)

    if session["models"] is None:
        session["models"] = load_models()
    frames = np.stack(list(session["frames"]), axis=0)
    c3d, detector = session["models"]
    feature = extract_live_clip_feature(frames, c3d)
    score = score_live_feature(feature, detector)
    session["score"] = float(score)
    session["status"] = "anomaly" if score >= 0.05 else "normal"
    return status(token)


def status(token):
    with _lock:
        session = _sessions.get(token)
        if session is None:
            raise LookupError("Live detection session not found")
        score = session["score"]
        return {
            "status": session["status"],
            "score": score,
            "updated_at": session["updated_at"],
        }


def preview(token):
    with _lock:
        session = _sessions.get(token)
        if session is None:
            raise LookupError("Live detection session not found")
        return session["preview"]


def delete_session(token):
    with _lock:
        _sessions.pop(token, None)
