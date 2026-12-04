import os
import cv2
import torch
import numpy as np
import tempfile
import subprocess

from data_loader import SingleVideoIter
from feature_extractor import to_segments
from network.c3d import C3D
from network.TorchUtils import TorchModel
from utils.utils import build_transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= CONFIG (UNCHANGED) =================
N_SEGMENTS = 32
SMOOTH_WINDOW = 3
PERCENTILE = 90
ABS_MIN_THRESHOLD = 0.030
ENTRY_THRESHOLD_CAP = 0.050
EXIT_DELTA = 0.005
MIN_CONSECUTIVE = 2
MIN_ANOMALY_AREA_RATIO = 0.15
# =====================================================

ALARM_SOUND_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "rename.wav"
)

# =====================================================
def load_models():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    c3d = C3D(
        pretrained=os.path.join(base, "c3d.pickle")
    ).to(DEVICE).eval()

    ad_model = TorchModel.load_model(
        os.path.join(base, "exps", "models", "epoch_80000.pt")
    )[1].to(DEVICE).eval()

    return c3d, ad_model


# =====================================================
def predict_video(video_path, c3d, ad_model):
    loader = SingleVideoIter(
        clip_length=16,
        frame_stride=1,
        video_path=video_path,
        video_transform=build_transforms("c3d"),
        return_label=False,
    )

    dl = torch.utils.data.DataLoader(loader, batch_size=1, shuffle=False)

    feats = []
    with torch.no_grad():
        for clip in dl:
            feats.append(c3d(clip.to(DEVICE)).cpu())

    feats = torch.cat(feats).numpy()
    feats = to_segments(feats, N_SEGMENTS)
    feats = torch.tensor(feats).float().to(DEVICE)

    with torch.no_grad():
       scores = ad_model.model(feats).cpu().numpy().flatten()

    return scores


# =====================================================
def analyze_scores(scores):
    scores_med = scores.copy()
    for i in range(1, len(scores) - 1):
        scores_med[i] = np.median(scores[i - 1:i + 2])

    scores_smooth = np.convolve(
        scores_med,
        np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW,
        mode="same"
    )

    mean_score = np.mean(scores_smooth)
    max_score = np.max(scores_smooth)

    perc_threshold = np.percentile(scores_smooth, PERCENTILE)
    entry_threshold = np.clip(
        0.6 * perc_threshold + 0.4 * mean_score,
        ABS_MIN_THRESHOLD,
        ENTRY_THRESHOLD_CAP
    )

    exit_threshold = max(entry_threshold - EXIT_DELTA, ABS_MIN_THRESHOLD)

    active, run, max_run = False, 0, 0
    mask = np.zeros_like(scores_smooth, dtype=int)

    for i, s in enumerate(scores_smooth):
        if not active and s >= entry_threshold:
            active, run = True, 1
        elif active and s >= exit_threshold:
            run += 1
        else:
            active, run = False, 0

        if active:
            mask[i] = 1
            max_run = max(max_run, run)

    area_ratio = np.sum(mask) / len(scores_smooth)

    is_anomaly = (
        max_score >= entry_threshold and
        max_run >= MIN_CONSECUTIVE and
        area_ratio >= MIN_ANOMALY_AREA_RATIO
    )

    return scores_smooth, entry_threshold, is_anomaly


# =====================================================
def generate_video_frames(input_video, output_path, scores, threshold, is_anomaly):
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_scores = np.zeros(total)
    for i in range(len(scores)):
        s = int(total * i / len(scores))
        e = int(total * (i + 1) / len(scores))
        frame_scores[s:e] = scores[i]

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),  # temp only
        fps,
        (w, h)
    )

    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if is_anomaly and frame_scores[i] >= threshold:
            cv2.rectangle(frame, (10, 10), (w - 10, h - 10), (0, 0, 255), 4)
            cv2.putText(
                frame, "ANOMALY",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3
            )

        out.write(frame)
        i += 1

    cap.release()
    out.release()
    return output_path


# =====================================================
def ffmpeg_encode_video(video_in, video_out, with_alarm):
    if with_alarm and os.path.exists(ALARM_SOUND_PATH):
        cmd = [
            "ffmpeg", "-y",
            "-i", video_in,
            "-stream_loop", "-1",
            "-i", ALARM_SOUND_PATH,
            "-shortest",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            video_out
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", video_in,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            video_out
        ]

    subprocess.run(cmd, check=True)


# =====================================================
def full_video_pipeline(input_video, output_video="anomaly_result_final.mp4"):
    c3d, ad_model = load_models()

    raw_scores = predict_video(input_video, c3d, ad_model)
    scores, threshold, is_anomaly = analyze_scores(raw_scores)

    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    generate_video_frames(input_video, temp_video, scores, threshold, is_anomaly)

    # 🔥 ALWAYS re-encode (FIX)
    ffmpeg_encode_video(
        temp_video,
        output_video,
        with_alarm=is_anomaly
    )

    os.remove(temp_video)

    return scores, threshold, is_anomaly, output_video
