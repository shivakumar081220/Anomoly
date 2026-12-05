import logging
import os
import shutil
import subprocess
import tempfile
from urllib.parse import quote

import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st

from backend.config import Config
from backend.inference import (
    MAX_VIDEO_SIZE_BYTES,
    SUPPORTED_VIDEO_EXTENSIONS,
    full_video_pipeline,
    load_models,
    validate_video,
)
from backend.services.anomaly_clip_service import generate_anomaly_clips
from backend.services.explainability_service import (
    create_explainability_artifacts,
    load_frame_timeline,
)

logger = logging.getLogger(__name__)
WORKSPACE_KEY = "_anomaly_video_workspace"
ANALYSIS_KEY = "_anomaly_video_analysis"


def main():
    st.set_page_config(page_title="Video Anomaly Detection", layout="wide")
    page = st.sidebar.radio(
        "ANOMOLOY",
        (
            "Video Analysis",
            "Live Monitoring",
            "Camera Management",
            "Anomaly Events",
        ),
    )
    if page == "Video Analysis":
        _render_video_analysis()
    elif page == "Live Monitoring":
        _render_live_monitoring()
    elif page == "Camera Management":
        _render_camera_management()
    else:
        _render_live_events()


def _render_video_analysis():
    st.title("Video Anomaly Detection")
    explainability_requested = st.checkbox(
        "Generate explainability evidence (frame timeline and C3D Grad-CAM)",
        value=False,
        help="This optional analysis adds feature extraction and attribution processing time.",
    )
    uploaded = st.file_uploader(
        "Upload a video",
        type=sorted(extension.lstrip(".") for extension in SUPPORTED_VIDEO_EXTENSIONS),
    )
    if uploaded is None:
        return
    if uploaded.size > MAX_VIDEO_SIZE_BYTES:
        st.error("Video exceeds the 200 MB upload limit.")
        return

    upload_key = (
        getattr(uploaded, "file_id", None),
        uploaded.name,
        uploaded.size,
    )
    if st.session_state.get("_anomaly_upload_key") != upload_key:
        _cleanup_workspace()
        st.session_state.pop(ANALYSIS_KEY, None)
        st.session_state["_anomaly_upload_key"] = upload_key

    if st.button("Analyze video", type="primary"):
        _analyze_upload(uploaded, explainability_requested)

    analysis = st.session_state.get(ANALYSIS_KEY)
    if analysis and analysis["upload_key"] == upload_key:
        _render_analysis(analysis)


def _analyze_upload(uploaded, explainability_requested):
    st.session_state.pop(ANALYSIS_KEY, None)
    workspace = tempfile.TemporaryDirectory(prefix="video-anomaly-")
    st.session_state[WORKSPACE_KEY] = workspace
    work_dir = workspace.name
    extension = os.path.splitext(uploaded.name)[1].lower()
    input_path = os.path.join(work_dir, "input" + extension)
    output_path = os.path.join(work_dir, "anomaly_result.mp4")
    explainability_path = os.path.join(work_dir, "explainability")
    clips_path = os.path.join(work_dir, "clips")

    try:
        uploaded.seek(0)
        with open(input_path, "wb") as destination:
            shutil.copyfileobj(uploaded, destination, length=1024 * 1024)
        uploaded.seek(0)

        with st.spinner("Analyzing the complete video and its 32 temporal model segments..."):
            metadata = validate_video(input_path)
            models = load_models()
            scores, threshold, is_anomaly, output_path = full_video_pipeline(
                input_path,
                output_video=output_path,
                model_instances=models,
            )
            try:
                clip_result = generate_anomaly_clips(
                    input_path,
                    clips_path,
                    scores,
                    threshold,
                    is_anomaly,
                    metadata["duration"],
                    os.path.basename(uploaded.name),
                    merge_tolerance_seconds=Config.ANOMALY_CLIP_MERGE_TOLERANCE_SECONDS,
                    minimum_duration_seconds=Config.ANOMALY_CLIP_MINIMUM_DURATION_SECONDS,
                    padding_seconds=Config.ANOMALY_CLIP_PADDING_SECONDS,
                    video_crf=Config.ANOMALY_CLIP_VIDEO_CRF,
                )
            except (OSError, ValueError, RuntimeError) as error:
                logger.exception("Streamlit anomaly clip generation failed")
                clip_result = {
                    "enabled": True,
                    "available": False,
                    "event_count": 0,
                    "events": [],
                    "archive_available": False,
                    "message": (
                        "Anomaly clips could not be generated; the model result "
                        "and processed video remain available. {}".format(error)
                    ),
                }

        explanation = None
        if explainability_requested:
            try:
                with st.spinner("Generating Grad-CAM and frame-level evidence..."):
                    explanation = create_explainability_artifacts(
                        input_path,
                        models,
                        scores,
                        threshold,
                        is_anomaly,
                        explainability_path,
                    )
                _attach_heatmaps(clip_result, explanation)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                logger.exception("Streamlit explainability generation failed")
                st.warning(
                    "Explainability could not be generated; the anomaly result "
                    "and extracted clips remain available. {}".format(error)
                )

        st.session_state[ANALYSIS_KEY] = {
            "upload_key": (
                getattr(uploaded, "file_id", None),
                uploaded.name,
                uploaded.size,
            ),
            "input_path": input_path,
            "output_path": output_path,
            "clips_path": clips_path,
            "explainability_path": explainability_path,
            "metadata": metadata,
            "scores": scores,
            "threshold": threshold,
            "is_anomaly": is_anomaly,
            "clip_result": clip_result,
            "explanation": explanation,
        }
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        logger.exception("Streamlit video processing failed")
        _cleanup_workspace()
        st.error("Video processing failed: {}".format(error))


def _render_analysis(analysis):
    input_path = analysis["input_path"]
    output_path = analysis["output_path"]
    metadata = analysis["metadata"]
    scores = analysis["scores"]
    threshold = analysis["threshold"]
    is_anomaly = analysis["is_anomaly"]
    clip_result = analysis["clip_result"]
    explanation = analysis["explanation"]

    st.subheader("Original video")
    st.video(input_path)
    st.subheader("Processed video")
    st.video(output_path)
    if is_anomaly:
        st.error("Anomaly detected")
        alarm_path = os.path.join(os.path.dirname(__file__), "backend", "rename.wav")
        with open(alarm_path, "rb") as audio_file:
            st.audio(audio_file.read(), format="audio/wav")
    else:
        st.success("No anomaly detected")

    st.subheader("Anomaly scores")
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(np.arange(len(scores)), scores, label="Anomaly score", linewidth=2)
    axis.axhline(
        y=threshold,
        color="red",
        linestyle="--",
        label="Threshold ({:.3f})".format(threshold),
    )
    axis.set_xlabel("Temporal segment")
    axis.set_ylabel("Score")
    axis.legend()
    axis.grid(True)
    st.pyplot(figure)
    plt.close(figure)
    st.caption(
        "Scores represent the model's 32 temporal segments, not independent "
        "frame-level predictions."
    )

    _render_anomaly_clips(analysis)
    if explanation is not None:
        _render_explainability(analysis)

    with open(output_path, "rb") as processed_file:
        st.download_button(
            "Download processed video",
            data=processed_file,
            file_name="anomaly_result.mp4",
            mime="video/mp4",
        )


def _render_anomaly_clips(analysis):
    st.subheader("Detected Anomalies")
    clip_result = analysis["clip_result"]
    st.write(clip_result["message"])
    events = clip_result.get("events", [])
    if not clip_result.get("available") or not events:
        return

    selected = st.selectbox(
        "Review event",
        options=list(range(len(events))),
        format_func=lambda index: "{} · {} – {}".format(
            events[index]["event_id"],
            events[index]["start_timestamp"],
            events[index]["end_timestamp"],
        ),
    )
    event = events[selected]
    original_timestamp = int(event["start_seconds"])
    st.caption(
        "Original video timestamp {} · event boundary resolution approximately "
        "{:.3f}s (one model segment); this player seeks to whole seconds.".format(
            event["start_timestamp"],
            event["timestamp_resolution_seconds"],
        )
    )
    st.video(
        analysis["input_path"],
        start_time=original_timestamp,
    )
    for heatmap in event.get("heatmaps", []):
        heatmap_path = os.path.join(
            analysis["explainability_path"],
            heatmap["filename"],
        )
        st.image(
            heatmap_path,
            caption="Grad-CAM · {} · model segment {}".format(
                heatmap["timestamp_label"],
                heatmap["segment_index"] + 1,
            ),
            use_container_width=True,
        )

    clip_path = os.path.join(analysis["clips_path"], event["filename"])
    thumbnail_path = os.path.join(analysis["clips_path"], event["thumbnail_filename"])
    st.image(thumbnail_path, caption=event["event_id"], use_container_width=True)
    st.video(clip_path)
    st.write(event["explanation"])
    st.caption(
        "Duration {:.2f}s · clip {:.2f}s · maximum score {:.5f} · "
        "average score {:.5f} · threshold {:.5f} · {} contributing segments".format(
            event["duration_seconds"],
            event["clip_duration_seconds"],
            event["maximum_score"],
            event["average_score"],
            event["threshold"],
            event["contributing_segments"],
        )
    )
    with open(clip_path, "rb") as clip_file:
        st.download_button(
            "Download {}".format(event["filename"]),
            data=clip_file,
            file_name=event["filename"],
            mime="video/mp4",
            key="download-{}".format(event["event_id"]),
        )
    if clip_result.get("archive_available"):
        archive_path = os.path.join(analysis["clips_path"], "anomaly_clips.zip")
        with open(archive_path, "rb") as archive_file:
            st.download_button(
                "Download all anomaly clips",
                data=archive_file,
                file_name="anomaly_clips.zip",
                mime="application/zip",
            )


def _render_explainability(analysis):
    explanation = analysis["explanation"]
    st.subheader("Explainable analysis")
    st.write(explanation["message"])
    st.caption(explanation["score_resolution"])
    st.caption(explanation["confidence"]["message"])
    try:
        timeline = load_frame_timeline(
            analysis["explainability_path"],
            max_points=1200,
        )
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logger.exception("Could not read the generated frame timeline")
        st.warning("The frame timeline is unavailable: {}".format(error))
        timeline = None
    if timeline is not None:
        timeline_times = (
            np.asarray(timeline["frame_indices"], dtype=np.float64)
            / explanation["fps"]
        )
        timeline_scores = np.asarray(timeline["scores"], dtype=np.float64)
        timeline_colors = np.where(
            analysis["is_anomaly"] & (timeline_scores >= analysis["threshold"]),
            "#ff777e",
            "#63d7a1",
        )
        figure, axis = plt.subplots(figsize=(9, 3))
        axis.plot(timeline_times, timeline_scores, color="#66d8df", linewidth=1.5)
        axis.scatter(timeline_times, timeline_scores, c=timeline_colors, s=8)
        axis.axhline(analysis["threshold"], color="#ff777e", linestyle="--")
        axis.set_xlabel("Video time (seconds)")
        axis.set_ylabel("Segment-projected score")
        axis.grid(True, alpha=0.2)
        st.pyplot(figure)
        plt.close(figure)

    top_segments = sorted(
        explanation["segments"],
        key=lambda item: item["score"],
        reverse=True,
    )[:8]
    for segment in top_segments:
        st.write(segment["explanation"])
    if explanation["heatmap_count"]:
        st.markdown("**Grad-CAM overlays**")
        heatmap_items = [
            segment
            for segment in explanation["segments"]
            if segment["heatmap"]
        ]
        columns = st.columns(3)
        for index, segment in enumerate(heatmap_items):
            heatmap = segment["heatmap"]
            image_path = os.path.join(
                analysis["explainability_path"],
                heatmap["filename"],
            )
            columns[index % len(columns)].image(
                image_path,
                caption="Segment {} · {} · score {:.5f}".format(
                    segment["segment_index"] + 1,
                    heatmap["timestamp_label"],
                    heatmap["segment_score"],
                ),
                use_container_width=True,
            )


def _attach_heatmaps(clip_result, explanation):
    if not clip_result.get("available") or not explanation.get("available"):
        return
    by_index = {
        segment["segment_index"]: segment["heatmap"]
        for segment in explanation["segments"]
        if segment.get("heatmap")
    }
    for event in clip_result.get("events", []):
        event["heatmaps"] = [
            dict(by_index[index], segment_index=index)
            for index in event["segment_indexes"]
            if index in by_index
        ]


def _cleanup_workspace():
    workspace = st.session_state.pop(WORKSPACE_KEY, None)
    if workspace is not None:
        workspace.cleanup()


def _render_live_monitoring():
    st.title("Live Monitoring")
    st.caption(
        "Scores are uncalibrated model outputs over rolling 16-frame clips; "
        "live status uses configured smoothing and persistence, not the offline 32-segment classification."
    )
    try:
        snapshot = _backend_request("/api/live/status")
    except RuntimeError as error:
        st.error(str(error))
        st.info("Start the Flask application with `python run.py` to use live camera APIs.")
        return

    metrics = st.columns(4)
    metrics[0].metric("Active cameras", snapshot["active_cameras"])
    metrics[1].metric("Detecting anomalies", snapshot["anomaly_cameras"])
    metrics[2].metric("Alerts today", snapshot["events_today"])
    metrics[3].metric(
        "Camera capacity",
        "{}/{}".format(
            snapshot["active_cameras"],
            snapshot["max_concurrent_cameras"],
        ),
    )
    cameras = snapshot["cameras"]
    if not cameras:
        st.info("No cameras configured yet. Add one under Camera Management.")
        return

    selected_id = st.selectbox(
        "Camera",
        options=[camera["id"] for camera in cameras],
        format_func=lambda camera_id: _camera_label(cameras, camera_id),
    )
    camera = next(item for item in cameras if item["id"] == selected_id)
    status = camera["monitoring"]
    status_cols = st.columns(4)
    status_cols[0].metric("Connection", status["connection_status"].title())
    status_cols[1].metric("Status", status["anomaly_status"].title())
    status_cols[2].metric(
        "Latest raw score",
        "—" if status["current_score"] is None else "{:.5f}".format(status["current_score"]),
    )
    status_cols[3].metric(
        "Processing FPS",
        "{:.2f}".format(status["processing_fps"]),
    )
    st.caption(
        "Location: {} · Threshold: {:.5f} · Inference latency: {} · End-to-end delay: {} · Dropped frames: {}".format(
            camera["location"] or "Not set",
            status["threshold"],
            (
                "—"
                if status["inference_latency_ms"] is None
                else "{:.1f} ms".format(status["inference_latency_ms"])
            ),
            (
                "—"
                if status["processing_delay_ms"] is None
                else "{:.1f} ms".format(status["processing_delay_ms"])
            ),
            status["dropped_frames"],
        )
    )
    if status.get("error"):
        st.warning(status["error"])

    action_cols = st.columns(3)
    if status["connection_status"] in ("running", "starting", "reconnecting"):
        if action_cols[0].button("Stop monitoring", key="streamlit-stop-" + selected_id):
            _run_camera_action(selected_id, "stop")
    elif camera["enabled"]:
        if action_cols[0].button("Start monitoring", key="streamlit-start-" + selected_id):
            _run_camera_action(selected_id, "start")
    else:
        action_cols[0].button("Camera disabled", disabled=True)
    preview_requested = action_cols[1].button(
        "Load preview frame",
        key="streamlit-preview-" + selected_id,
        disabled=status["connection_status"] != "running",
    )
    action_cols[2].markdown(
        "[Open Flask live dashboard]({}/live)".format(
            Config.STREAMLIT_BACKEND_URL
        )
    )
    if preview_requested:
        try:
            frame = _backend_mjpeg_frame(
                "/api/live/cameras/{}/stream.mjpg".format(quote(selected_id, safe=""))
            )
            st.image(frame, caption="Latest available live frame (one-time preview)")
        except RuntimeError as error:
            st.warning(str(error))

    st.subheader("Recent camera events")
    try:
        events = _backend_request(
            "/api/live/cameras/{}/events?limit=10".format(quote(selected_id, safe=""))
        )
    except RuntimeError as error:
        st.error(str(error))
        return
    _render_streamlit_events(events, "camera-" + selected_id)


def _render_camera_management():
    st.title("Camera Management")
    st.caption(
        "RTSP URLs and credentials are sent only to the configured Flask backend; "
        "camera secrets are encrypted at rest there and are never returned by its API."
    )
    with st.form("streamlit-add-camera", clear_on_submit=True):
        st.subheader("Add camera")
        name = st.text_input("Camera name")
        source = st.text_input(
            "Device index or stream URL",
            type="password",
            help="Examples: 0 or rtsp://<camera-ip>:<port>/<stream-path>",
        )
        username = st.text_input("Optional username", type="password")
        password = st.text_input("Optional password", type="password")
        location = st.text_input("Location")
        add_camera = st.form_submit_button("Add camera")
    if add_camera:
        try:
            _backend_request(
                "/api/cameras",
                method="POST",
                json_payload={
                    "name": name,
                    "source": source,
                    "username": username,
                    "password": password,
                    "location": location,
                },
            )
            st.success("Camera configuration saved.")
            st.rerun()
        except RuntimeError as error:
            st.error(str(error))

    try:
        cameras = _backend_request("/api/cameras")["cameras"]
    except RuntimeError as error:
        st.error(str(error))
        st.info("Start the Flask application with `python run.py` to use camera APIs.")
        return
    if not cameras:
        st.info("No cameras are configured.")
        return

    st.subheader("Configured cameras")
    for camera in cameras:
        with st.container():
            st.markdown("**{}** · {}".format(camera["name"], camera["location"] or "Location not set"))
            st.caption(
                "{} · {} · threshold {:.5f} · sampling {:.2f} FPS".format(
                    camera["source_display"],
                    "Enabled" if camera["enabled"] else "Disabled",
                    camera["threshold"],
                    camera["sampling_fps"],
                )
            )
            monitoring = camera["monitoring"]
            columns = st.columns(3)
            if monitoring["connection_status"] in ("running", "starting", "reconnecting"):
                if columns[0].button("Stop", key="streamlit-stop-admin-" + camera["id"]):
                    _run_camera_action(camera["id"], "stop")
            elif camera["enabled"]:
                if columns[0].button("Start", key="streamlit-start-admin-" + camera["id"]):
                    _run_camera_action(camera["id"], "start")
            else:
                columns[0].button("Disabled", disabled=True, key="disabled-" + camera["id"])
            if columns[1].button("Test connection", key="streamlit-test-" + camera["id"]):
                try:
                    result = _backend_request(
                        "/api/cameras/{}/test".format(quote(camera["id"], safe="")),
                        method="POST",
                    )
                    st.success(result["message"])
                except RuntimeError as error:
                    st.error(str(error))
            if columns[2].button("Remove", key="streamlit-delete-" + camera["id"]):
                try:
                    _backend_request(
                        "/api/cameras/{}".format(quote(camera["id"], safe="")),
                        method="DELETE",
                    )
                    st.success("Camera removed and its worker stopped.")
                    st.rerun()
                except RuntimeError as error:
                    st.error(str(error))

    selected_id = st.selectbox(
        "Edit camera",
        options=[camera["id"] for camera in cameras],
        format_func=lambda camera_id: _camera_label(cameras, camera_id),
    )
    selected = next(item for item in cameras if item["id"] == selected_id)
    with st.form("streamlit-edit-camera"):
        st.subheader("Update camera settings")
        edit_name = st.text_input("Name", value=selected["name"])
        edit_location = st.text_input("Location", value=selected["location"])
        cols = st.columns(2)
        edit_sampling = cols[0].number_input(
            "Sampling FPS", min_value=0.1, max_value=30.0,
            value=float(selected["sampling_fps"]), step=0.1,
        )
        edit_threshold = cols[1].number_input(
            "Raw anomaly threshold", min_value=0.0, max_value=1.0,
            value=float(selected["threshold"]), step=0.005, format="%.5f",
        )
        edit_persistence = cols[0].number_input(
            "Persistence samples", min_value=1, max_value=30,
            value=int(selected["persistence_frames"]), step=1,
        )
        edit_cooldown = cols[1].number_input(
            "Alert cooldown seconds", min_value=0.0, max_value=3600.0,
            value=float(selected["cooldown_seconds"]), step=1.0,
        )
        edit_enabled = st.checkbox("Enabled", value=selected["enabled"])
        edit_alerts = st.checkbox("Alerts enabled", value=selected["alerts_enabled"])
        edit_recording = st.selectbox(
            "Recording mode",
            ("off", "events", "continuous"),
            index=("off", "events", "continuous").index(selected["recording_mode"]),
        )
        edit_submit = st.form_submit_button("Save camera settings")
    if edit_submit:
        try:
            _backend_request(
                "/api/cameras/{}".format(quote(selected_id, safe="")),
                method="PUT",
                json_payload={
                    "name": edit_name,
                    "location": edit_location,
                    "sampling_fps": edit_sampling,
                    "threshold": edit_threshold,
                    "persistence_frames": edit_persistence,
                    "cooldown_seconds": edit_cooldown,
                    "enabled": edit_enabled,
                    "alerts_enabled": edit_alerts,
                    "recording_mode": edit_recording,
                },
            )
            st.success("Camera settings updated.")
            st.rerun()
        except RuntimeError as error:
            st.error(str(error))


def _render_live_events():
    st.title("Anomaly Events")
    try:
        cameras = _backend_request("/api/cameras")["cameras"]
    except RuntimeError as error:
        st.error(str(error))
        st.info("Start the Flask application with `python run.py` to use event history.")
        return
    camera_options = [""] + [camera["id"] for camera in cameras]
    filters = st.columns(4)
    selected_camera = filters[0].selectbox(
        "Camera",
        options=camera_options,
        format_func=lambda camera_id: "All cameras" if not camera_id else _camera_label(cameras, camera_id),
    )
    status = filters[1].selectbox(
        "Event status",
        ("", "active", "closed", "interrupted"),
        format_func=lambda value: "All statuses" if not value else value.title(),
    )
    severity = filters[2].selectbox(
        "Severity",
        ("", "low", "medium", "high"),
        format_func=lambda value: "All severities" if not value else value.title(),
    )
    reviewed = filters[3].selectbox(
        "Review status",
        ("", "false", "true"),
        format_func=lambda value: {
            "": "All",
            "false": "Unreviewed",
            "true": "Reviewed",
        }[value],
    )
    query = []
    for key, value in (
        ("camera_id", selected_camera),
        ("status", status),
        ("severity", severity),
        ("reviewed", reviewed),
    ):
        if value:
            query.append("{}={}".format(key, quote(value, safe="")))
    path = "/api/live/events?limit=250"
    if query:
        path += "&" + "&".join(query)
    try:
        events = _backend_request(path)
    except RuntimeError as error:
        st.error(str(error))
        return
    _render_streamlit_events(events, "all-events")


def _render_streamlit_events(events, key_prefix):
    if not events:
        st.info("No events match the current filters.")
        return
    for event in events:
        label = "{} · {} · {} · raw score {:.5f}".format(
            event["camera_name"],
            event["detected_at"],
            event["severity"].upper(),
            event["maximum_score"],
        )
        with st.expander(label):
            st.caption(
                "Location: {} · Status: {} · Threshold: {:.5f} · Start: {} · End: {}".format(
                    event["location"] or "Not set",
                    event["status"],
                    event["threshold"],
                    event["start_at"],
                    event["end_at"] or "In progress",
                )
            )
            if event.get("thumbnail_url"):
                try:
                    st.image(
                        _backend_media(event["thumbnail_url"]),
                        caption="Evidence frame",
                        use_container_width=True,
                    )
                except RuntimeError as error:
                    st.warning(str(error))
            if event.get("xai_url"):
                try:
                    st.image(
                        _backend_media(event["xai_url"]),
                        caption="Live Grad-CAM evidence",
                        use_container_width=True,
                    )
                except RuntimeError as error:
                    st.warning(str(error))
            if event.get("clip_url"):
                try:
                    clip = _backend_media(event["clip_url"])
                    st.video(clip)
                    st.download_button(
                        "Download event clip",
                        clip,
                        file_name="live-anomaly-{}.mp4".format(event["id"]),
                        mime="video/mp4",
                        key="streamlit-download-" + key_prefix + "-" + event["id"],
                    )
                except RuntimeError as error:
                    st.warning(str(error))
            if st.button(
                "Mark unreviewed" if event["reviewed"] else "Mark reviewed",
                key="streamlit-review-" + key_prefix + "-" + event["id"],
            ):
                try:
                    _backend_request(
                        "/api/live/events/{}/review".format(
                            quote(event["id"], safe="")
                        ),
                        method="PATCH",
                        json_payload={"reviewed": not event["reviewed"]},
                    )
                    st.rerun()
                except RuntimeError as error:
                    st.error(str(error))


def _camera_label(cameras, camera_id):
    camera = next(item for item in cameras if item["id"] == camera_id)
    return "{}{}".format(
        camera["name"],
        " · " + camera["location"] if camera["location"] else "",
    )


def _run_camera_action(camera_id, action):
    try:
        _backend_request(
            "/api/cameras/{}/{}".format(quote(camera_id, safe=""), action),
            method="POST",
        )
        st.success("Camera {} request accepted.".format(action))
        st.rerun()
    except RuntimeError as error:
        st.error(str(error))


def _backend_headers():
    headers = {"Accept": "application/json"}
    if Config.CAMERA_API_KEY:
        headers["X-Camera-API-Key"] = Config.CAMERA_API_KEY
    return headers


def _backend_request(path, method="GET", json_payload=None):
    url = Config.STREAMLIT_BACKEND_URL + path
    try:
        response = requests.request(
            method,
            url,
            json=json_payload,
            headers=_backend_headers(),
            timeout=10,
        )
    except requests.RequestException as error:
        raise RuntimeError(
            "Could not reach the Flask camera service at {}.".format(
                Config.STREAMLIT_BACKEND_URL
            )
        ) from error
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not response.ok or not payload.get("success"):
        message = payload.get("error", {}).get("message")
        raise RuntimeError(message or "The Flask camera service rejected the request.")
    return payload.get("data")


def _backend_media(path):
    try:
        response = requests.get(
            Config.STREAMLIT_BACKEND_URL + path,
            headers=_backend_headers(),
            timeout=30,
        )
    except requests.RequestException as error:
        raise RuntimeError("Could not retrieve the event media from Flask.") from error
    if not response.ok:
        raise RuntimeError("The requested event media is not available.")
    return response.content


def _backend_mjpeg_frame(path):
    try:
        response = requests.get(
            Config.STREAMLIT_BACKEND_URL + path,
            headers=_backend_headers(),
            stream=True,
            timeout=(5, 5),
        )
    except requests.RequestException as error:
        raise RuntimeError("Could not connect to the live camera preview.") from error
    try:
        if not response.ok:
            raise RuntimeError("The live camera preview is unavailable.")
        jpeg_data = bytearray()
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                jpeg_data.extend(chunk)
                start = jpeg_data.find(b"\xff\xd8")
                end = jpeg_data.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                if start >= 0 and end >= 0:
                    return bytes(jpeg_data[start : end + 2])
                if len(jpeg_data) > 2 * 1024 * 1024:
                    break
    except requests.RequestException as error:
        raise RuntimeError("Timed out while reading a live preview frame.") from error
    finally:
        response.close()
    raise RuntimeError("The camera did not provide a preview frame.")


if __name__ == "__main__":
    main()
