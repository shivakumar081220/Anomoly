import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache

import cv2
import numpy as np
import torch

from backend.config import Config
from feature_extractor import to_segments
from network.TorchUtils import TorchModel
from network.c3d import C3D
from utils.utils import build_transforms, get_torch_device


DEVICE = get_torch_device()
N_SEGMENTS = 32
CLIP_LENGTH = 16
SMOOTH_WINDOW = 3
PERCENTILE = 90
ABS_MIN_THRESHOLD = 0.030
ENTRY_THRESHOLD_CAP = 0.050
EXIT_DELTA = 0.005
MIN_CONSECUTIVE = 2
MIN_ANOMALY_AREA_RATIO = 0.15
MAX_VIDEO_SIZE_BYTES = Config.MAX_VIDEO_SIZE_BYTES
SUPPORTED_VIDEO_EXTENSIONS = {
    ".avi",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpeg4",
    ".mpg",
}

ALARM_SOUND_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rename.wav")
C3D_WEIGHTS_PATH = Config.C3D_WEIGHTS_PATH
DETECTOR_WEIGHTS_PATH = Config.DETECTOR_WEIGHTS_PATH


def validate_video(video_path, max_size_bytes=MAX_VIDEO_SIZE_BYTES):
    if not os.path.isfile(video_path):
        raise FileNotFoundError("Video file does not exist: {}".format(video_path))
    if os.path.splitext(video_path)[1].lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("Unsupported video format: {}".format(os.path.splitext(video_path)[1]))
    if os.path.getsize(video_path) == 0:
        raise ValueError("Video file is empty")
    if os.path.getsize(video_path) > max_size_bytes:
        raise ValueError("Video exceeds the 200 MB processing limit")

    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV could not open the video; it may be corrupt or unsupported")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if (
            not np.isfinite(fps)
            or fps <= 0
            or width <= 0
            or height <= 0
            or frame_count <= 0
        ):
            raise ValueError("Video has missing or invalid FPS, dimensions, or frame count")
        return {
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "duration": frame_count / fps,
        }
    finally:
        capture.release()


@lru_cache(maxsize=1)
def load_models(c3d_weights_path=None, detector_weights_path=None):
    c3d_weights_path = c3d_weights_path or C3D_WEIGHTS_PATH
    detector_weights_path = detector_weights_path or DETECTOR_WEIGHTS_PATH
    for model_path in (c3d_weights_path, detector_weights_path):
        if not os.path.isfile(model_path):
            raise FileNotFoundError("Required model file is missing: {}".format(model_path))

    c3d = C3D(pretrained=c3d_weights_path).to(DEVICE).eval()
    detector = TorchModel.load_model(detector_weights_path)[1].to(DEVICE).eval()
    if not hasattr(detector, "model"):
        raise TypeError("Anomaly detector checkpoint has an unsupported structure")
    return c3d, detector


def iter_video_clips(video_path, clip_length=CLIP_LENGTH, frame_stride=1):
    if clip_length <= 0 or frame_stride <= 0:
        raise ValueError("Clip length and frame stride must be positive")
    source_clip_length = clip_length * frame_stride
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not decode the video")

    frames = []
    try:
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(frames) == source_clip_length:
                yield np.stack(frames[::frame_stride], axis=0)
                frames = []
        if frames:
            frames.extend([frames[-1]] * (source_clip_length - len(frames)))
            yield np.stack(frames[::frame_stride], axis=0)
    finally:
        capture.release()


def extract_video_features(video_path, c3d):
    validate_video(video_path)
    transform = build_transforms("c3d")
    features = []

    with torch.no_grad():
        for clip in iter_video_clips(video_path):
            clip_tensor = transform(torch.from_numpy(clip)).unsqueeze(0).to(DEVICE)
            output = c3d(clip_tensor)
            if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] != 4096:
                raise ValueError("C3D must return one 4,096-dimensional feature per clip")
            if not torch.isfinite(output).all():
                raise ValueError("C3D returned NaN or infinite features")
            features.append(output[0].detach().cpu().numpy())

    if not features:
        raise ValueError("No decodable video frames were found")
    return np.stack(features)


def extract_live_clip_feature(frames_rgb, c3d):
    frames = np.asarray(frames_rgb)
    if frames.ndim != 4 or frames.shape[0] != CLIP_LENGTH or frames.shape[3] != 3:
        raise ValueError("Live C3D input must contain 16 RGB frames")
    if frames.dtype != np.uint8 or frames.shape[1] == 0 or frames.shape[2] == 0:
        raise ValueError("Live RGB frames must be non-empty uint8 images")

    transform = build_transforms("c3d")
    clip_tensor = transform(torch.from_numpy(np.ascontiguousarray(frames)))
    device = next(c3d.parameters(), None)
    device = device.device if device is not None else DEVICE
    with torch.no_grad():
        output = c3d(clip_tensor.unsqueeze(0).to(device))
    if output.ndim != 2 or output.shape != (1, 4096):
        raise ValueError("C3D must return one 4,096-dimensional feature per live clip")
    if not torch.isfinite(output).all():
        raise ValueError("C3D returned NaN or infinite live features")
    return output[0].detach().cpu().numpy()


def score_clip_features(clip_features, ad_model):
    clip_features = np.asarray(clip_features, dtype=np.float32)
    if (
        clip_features.ndim != 2
        or clip_features.shape[0] == 0
        or clip_features.shape[1] != 4096
        or not np.isfinite(clip_features).all()
    ):
        raise ValueError("C3D clip features must be a non-empty finite 4,096-dimensional array")
    segment_features = to_segments(clip_features, N_SEGMENTS)
    model_input = torch.as_tensor(segment_features, dtype=torch.float32, device=DEVICE)
    detector_model = ad_model.model if hasattr(ad_model, "model") else ad_model
    with torch.no_grad():
        scores = detector_model(model_input).detach().cpu().numpy().reshape(-1)
    if scores.size != N_SEGMENTS or not np.isfinite(scores).all():
        raise ValueError("Anomaly detector returned invalid scores")
    return scores


def score_live_feature(feature, ad_model):
    descriptor = np.asarray(feature, dtype=np.float32)
    if descriptor.shape != (4096,) or not np.isfinite(descriptor).all():
        raise ValueError("Live detector input must be one finite 4,096-dimensional feature")
    norm = float(np.linalg.norm(descriptor))
    if norm > 0:
        descriptor = descriptor / norm

    model_input = torch.as_tensor(
        descriptor.reshape(1, 1, 4096),
        dtype=torch.float32,
        device=DEVICE,
    )
    detector_model = ad_model.model if hasattr(ad_model, "model") else ad_model
    with torch.no_grad():
        output = detector_model(model_input)
    if output.shape != (1, 1, 1) or not torch.isfinite(output).all():
        raise ValueError("Anomaly detector returned an invalid live score")
    score = float(output[0, 0, 0].detach().cpu().item())
    if not 0 <= score <= 1:
        raise ValueError("Anomaly detector returned a score outside [0, 1]")
    return score


def predict_video(video_path, c3d, ad_model):
    clip_features = extract_video_features(video_path, c3d)
    return score_clip_features(clip_features, ad_model)


def analyze_scores(scores):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")

    scores_med = scores.copy()
    for index in range(1, len(scores) - 1):
        scores_med[index] = np.median(scores[index - 1:index + 2])

    left = (SMOOTH_WINDOW - 1) // 2
    right = SMOOTH_WINDOW - 1 - left
    padded_scores = np.pad(scores_med, (left, right), mode="edge")
    scores_smooth = np.convolve(
        padded_scores,
        np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW,
        mode="valid",
    )

    mean_score = np.mean(scores_smooth)
    max_score = np.max(scores_smooth)
    percentile_threshold = np.percentile(scores_smooth, PERCENTILE)
    entry_threshold = np.clip(
        0.6 * percentile_threshold + 0.4 * mean_score,
        ABS_MIN_THRESHOLD,
        ENTRY_THRESHOLD_CAP,
    )
    exit_threshold = max(entry_threshold - EXIT_DELTA, ABS_MIN_THRESHOLD)

    active = False
    run = 0
    max_run = 0
    mask = np.zeros_like(scores_smooth, dtype=int)
    for index, score in enumerate(scores_smooth):
        if not active and score >= entry_threshold:
            active, run = True, 1
        elif active and score >= exit_threshold:
            run += 1
        else:
            active, run = False, 0
        if active:
            mask[index] = 1
            max_run = max(max_run, run)

    area_ratio = np.sum(mask) / len(scores_smooth)
    is_anomaly = (
        max_score >= entry_threshold
        and max_run >= MIN_CONSECUTIVE
        and area_ratio >= MIN_ANOMALY_AREA_RATIO
    )
    return scores_smooth, float(entry_threshold), bool(is_anomaly)


def generate_video_frames(
    input_video,
    output_path,
    scores,
    threshold,
    is_anomaly,
    object_detections=None,
):
    metadata = validate_video(input_video)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Scores must be a non-empty finite sequence")

    capture = cv2.VideoCapture(input_video)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not decode the input video")

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        metadata["fps"],
        (metadata["width"], metadata["height"]),
    )
    if not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError("OpenCV could not create the processed video")

    detections_by_frame = {
        int(item["frame_index"]): item
        for item in (object_detections or [])
        if item.get("anomaly_associated")
    }
    frame_index = 0
    try:
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                break
            score_index = min(frame_index * len(scores) // metadata["frame_count"], len(scores) - 1)
            is_suspicious = bool(is_anomaly and scores[score_index] >= threshold)
            if is_suspicious:
                cv2.rectangle(
                    frame,
                    (10, 10),
                    (max(10, metadata["width"] - 10), max(10, metadata["height"] - 10)),
                    (0, 0, 255),
                    4,
                )
                cv2.putText(
                    frame,
                    "ANOMALY",
                    (30, min(50, metadata["height"] - 1)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3,
                )
                if object_detections is not None:
                    cv2.putText(
                        frame,
                        "Score {:.4f} | {:.2f}s".format(
                            scores[score_index],
                            frame_index / metadata["fps"],
                        ),
                        (30, min(82, metadata["height"] - 1)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 255),
                        2,
                    )
                    detection = detections_by_frame.get(frame_index)
                    if detection:
                        for item in detection["objects"]:
                            bbox = item["bbox"]
                            x1, y1 = bbox["x1"], bbox["y1"]
                            x2, y2 = bbox["x2"], bbox["y2"]
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 220, 0), 2)
                            label = "{} {:.2f}".format(
                                item["class_name"],
                                item["confidence"],
                            )
                            label_y = max(15, y1 - 7)
                            cv2.putText(
                                frame,
                                label,
                                (x1, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (255, 220, 0),
                                2,
                            )
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    if frame_index == 0 or not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("Processed video contains no frames")
    return output_path


def _video_has_audio(video_path):
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                video_path,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        return bool(result.stdout.strip())

    ffmpeg = _ffmpeg_executable()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", video_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    return re.search(r"\bAudio:", result.stderr) is not None


def _ffmpeg_executable():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        return ffmpeg
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise FileNotFoundError("FFmpeg is required to encode the processed video") from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg_encode_video(video_in, video_out, with_alarm, original_video=None):
    ffmpeg = _ffmpeg_executable()
    if os.path.splitext(video_out)[1].lower() != ".mp4":
        raise ValueError("Processed video output must use the .mp4 extension")

    command = [ffmpeg, "-y", "-i", video_in]
    if original_video is not None:
        command.extend(["-i", original_video])

    if with_alarm:
        if not os.path.isfile(ALARM_SOUND_PATH):
            raise FileNotFoundError("Alarm audio file is missing: {}".format(ALARM_SOUND_PATH))
        if original_video is not None and _video_has_audio(original_video):
            command.extend(["-stream_loop", "-1", "-i", ALARM_SOUND_PATH])
            command.extend(
                [
                    "-filter_complex",
                    "[1:a:0][2:a:0]amix=inputs=2:duration=longest:dropout_transition=0[audio]",
                    "-map",
                    "0:v:0",
                    "-map",
                    "[audio]",
                ]
            )
        else:
            command.extend(["-stream_loop", "-1", "-i", ALARM_SOUND_PATH])
            alarm_input = "2:a:0" if original_video is not None else "1:a:0"
            command.extend(["-map", "0:v:0", "-map", alarm_input])
        command.extend(["-shortest", "-c:a", "aac"])
    else:
        command.extend(["-map", "0:v:0"])
        if original_video is not None and _video_has_audio(original_video):
            command.extend(
                [
                    "-filter_complex",
                    "[1:a:0]apad[audio]",
                    "-map",
                    "[audio]",
                    "-shortest",
                ]
            )
        command.extend(["-c:a", "aac"])

    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", video_out])
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg encoding failed with exit code {}: {}".format(
                result.returncode,
                result.stderr.strip(),
            )
        )


def full_video_pipeline(input_video, output_video=None, model_instances=None):
    validate_video(input_video)
    generated_output = output_video is None
    if generated_output:
        descriptor, output_video = tempfile.mkstemp(suffix=".mp4", prefix="anomaly-result-")
        os.close(descriptor)
    if os.path.abspath(input_video) == os.path.abspath(output_video):
        raise ValueError("Output video must not overwrite the input video")
    if os.path.splitext(output_video)[1].lower() != ".mp4":
        raise ValueError("Processed video output must use the .mp4 extension")

    temporary_video = None
    completed = False
    try:
        c3d, ad_model = model_instances or load_models()
        raw_scores = predict_video(input_video, c3d, ad_model)
        scores, threshold, is_anomaly = analyze_scores(raw_scores)

        descriptor, temporary_video = tempfile.mkstemp(suffix=".mp4", prefix="anomaly-frames-")
        os.close(descriptor)
        generate_video_frames(input_video, temporary_video, scores, threshold, is_anomaly)
        ffmpeg_encode_video(
            temporary_video,
            output_video,
            with_alarm=is_anomaly,
            original_video=input_video,
        )
        if not os.path.isfile(output_video) or os.path.getsize(output_video) == 0:
            raise RuntimeError("FFmpeg did not create a valid output video")
        completed = True
        return scores, threshold, is_anomaly, output_video
    finally:
        if temporary_video is not None and os.path.exists(temporary_video):
            os.remove(temporary_video)
        if not completed and generated_output and os.path.exists(output_video):
            os.remove(output_video)
