
<<<<<<< HEAD
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import os

from backend.inference import full_video_pipeline

st.set_page_config(
    page_title="Video Anomaly Detection",
    layout="centered"
)

st.title("🚨 Video Anomaly Detection")

# ================= UPLOAD =================
uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mpeg4"]
)

if uploaded:
    input_path = "input_video.mp4"
    with open(input_path, "wb") as f:
        f.write(uploaded.read())

    # ================= PROCESS =================
    with st.spinner("Processing video..."):
        scores, threshold, is_anomaly, output_path = full_video_pipeline(input_path)

    # ================= OUTPUT VIDEO =================
    st.subheader("🎥 Output Video")
    with open(output_path, "rb") as f:
        st.video(f.read())

    # ================= RESULT =================
    if is_anomaly:
        st.error("🚨 Anomaly Detected")

        # 🔊 Play alarm explicitly (browser-safe)
        with open("backend/rename.wav", "rb") as audio:
            st.audio(audio.read(), format="audio/wav")
    else:
        st.success("✅ No anomaly detected")

    # ================= GRAPH =================
    st.subheader("📊 Anomaly Score Graph")

    x = np.arange(len(scores))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, scores, label="Anomaly Score", linewidth=2)
    ax.axhline(
        y=threshold,
        color="red",
        linestyle="--",
        label=f"Threshold ({threshold:.3f})"
    )

    ax.set_xlabel("Segment Index (32)")
    ax.set_ylabel("Score")
    ax.set_title("Anomaly Score vs Segments")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # ================= DOWNLOAD =================
    with open(output_path, "rb") as f:
        st.download_button(
            "⬇ Download Output Video (with alarm)",
            f,
            file_name="anomaly_result.mp4",
            mime="video/mp4"
        )
=======
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import os

from backend.inference import full_video_pipeline

st.set_page_config(
    page_title="Video Anomaly Detection",
    layout="centered"
)

st.title("🚨 Video Anomaly Detection")

# ================= UPLOAD =================
uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mpeg4"]
)

if uploaded:
    input_path = "input_video.mp4"
    with open(input_path, "wb") as f:
        f.write(uploaded.read())

    # ================= PROCESS =================
    with st.spinner("Processing video..."):
        scores, threshold, is_anomaly, output_path = full_video_pipeline(input_path)

    # ================= OUTPUT VIDEO =================
    st.subheader("🎥 Output Video")
    with open(output_path, "rb") as f:
        st.video(f.read())

    # ================= RESULT =================
    if is_anomaly:
        st.error("🚨 Anomaly Detected")

        # 🔊 Play alarm explicitly (browser-safe)
        with open("backend/rename.wav", "rb") as audio:
            st.audio(audio.read(), format="audio/wav")
    else:
        st.success("✅ No anomaly detected")

    # ================= GRAPH =================
    st.subheader("📊 Anomaly Score Graph")

    x = np.arange(len(scores))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, scores, label="Anomaly Score", linewidth=2)
    ax.axhline(
        y=threshold,
        color="red",
        linestyle="--",
        label=f"Threshold ({threshold:.3f})"
    )

    ax.set_xlabel("Segment Index (32)")
    ax.set_ylabel("Score")
    ax.set_title("Anomaly Score vs Segments")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # ================= DOWNLOAD =================
    with open(output_path, "rb") as f:
        st.download_button(
            "⬇ Download Output Video (with alarm)",
            f,
            file_name="anomaly_result.mp4",
            mime="video/mp4"
        )
>>>>>>> master
