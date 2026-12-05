import logging
import math
import os
import shutil
import subprocess
import zipfile

import cv2
import numpy as np

from backend.inference import _ffmpeg_executable


logger = logging.getLogger(__name__)


def build_anomaly_events(
    scores,
    threshold,
    is_anomaly,
    duration,
    merge_tolerance_seconds=0.5,
    minimum_duration_seconds=1.0,
    padding_seconds=3.0,
    original_filename=None,
):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a non-empty finite sequence")
    if not math.isfinite(float(threshold)):
        raise ValueError("Anomaly threshold must be finite")
    if not math.isfinite(float(duration)) or duration <= 0:
        raise ValueError("Video duration must be positive and finite")
    for name, value in (
        ("merge tolerance", merge_tolerance_seconds),
        ("minimum event duration", minimum_duration_seconds),
        ("clip padding", padding_seconds),
    ):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError("{} must be non-negative and finite".format(name))

    if not is_anomaly:
        return []

    segment_duration = float(duration) / values.size
    groups = []
    current = []
    for index, score in enumerate(values):
        if score < threshold:
            continue
        if current:
            previous_end = (current[-1] + 1) * segment_duration
            current_start = index * segment_duration
            if current_start - previous_end > merge_tolerance_seconds:
                groups.append(current)
                current = []
        current.append(index)
    if current:
        groups.append(current)

    events = []
    for indexes in groups:
        start = indexes[0] * segment_duration
        end = (indexes[-1] + 1) * segment_duration
        if end - start < minimum_duration_seconds:
            continue
        events.append(
            {
                "segment_indexes": list(indexes),
                "scores": [float(values[index]) for index in indexes],
                "start_seconds": start,
                "end_seconds": end,
                "clip_start_seconds": max(0.0, start - padding_seconds),
                "clip_end_seconds": min(float(duration), end + padding_seconds),
            }
        )

    merged = []
    for event in events:
        if merged and event["clip_start_seconds"] <= merged[-1]["clip_end_seconds"]:
            previous = merged[-1]
            previous["segment_indexes"].extend(event["segment_indexes"])
            previous["scores"].extend(event["scores"])
            previous["start_seconds"] = min(
                previous["start_seconds"],
                event["start_seconds"],
            )
            previous["end_seconds"] = max(
                previous["end_seconds"],
                event["end_seconds"],
            )
            previous["clip_start_seconds"] = min(
                previous["clip_start_seconds"],
                event["clip_start_seconds"],
            )
            previous["clip_end_seconds"] = max(
                previous["clip_end_seconds"],
                event["clip_end_seconds"],
            )
        else:
            merged.append(dict(event))

    metadata = []
    for index, event in enumerate(merged, 1):
        segment_scores = event["scores"]
        event_start = event["start_seconds"]
        event_end = event["end_seconds"]
        clip_start = event["clip_start_seconds"]
        clip_end = event["clip_end_seconds"]
        event_id = "anomaly_{:03d}".format(index)
        metadata.append(
            {
                "event_id": event_id,
                "filename": event_id + ".mp4",
                "thumbnail_filename": event_id + ".jpg",
                "original_filename": original_filename,
                "start_seconds": round(event_start, 3),
                "end_seconds": round(event_end, 3),
                "start_timestamp": _format_timestamp(event_start),
                "end_timestamp": _format_timestamp(event_end),
                "duration_seconds": round(event_end - event_start, 3),
                "clip_start_seconds": round(clip_start, 3),
                "clip_end_seconds": round(clip_end, 3),
                "clip_duration_seconds": round(clip_end - clip_start, 3),
                "maximum_score": float(max(segment_scores)),
                "average_score": float(np.mean(segment_scores)),
                "threshold": float(threshold),
                "contributing_segments": len(event["segment_indexes"]),
                "segment_indexes": list(event["segment_indexes"]),
                "timestamp_resolution_seconds": round(segment_duration, 3),
                "explanation": (
                    "The detector marked {} temporal segment{} above its "
                    "threshold (maximum {:.5f}, average {:.5f}). Event "
                    "boundaries are approximate at the model's segment "
                    "resolution; no specific action or object is inferred."
                ).format(
                    len(event["segment_indexes"]),
                    "" if len(event["segment_indexes"]) == 1 else "s",
                    max(segment_scores),
                    float(np.mean(segment_scores)),
                ),
                "heatmaps": [],
            }
        )
    return metadata


def generate_anomaly_clips(
    video_path,
    output_dir,
    scores,
    threshold,
    is_anomaly,
    duration,
    original_filename,
    merge_tolerance_seconds=0.5,
    minimum_duration_seconds=1.0,
    padding_seconds=3.0,
    video_crf=18,
):
    events = build_anomaly_events(
        scores,
        threshold,
        is_anomaly,
        duration,
        merge_tolerance_seconds=merge_tolerance_seconds,
        minimum_duration_seconds=minimum_duration_seconds,
        padding_seconds=padding_seconds,
        original_filename=original_filename,
    )
    if not events:
        return {
            "enabled": True,
            "available": True,
            "event_count": 0,
            "events": [],
            "archive_available": False,
            "message": "No suspicious model segments met the configured event rules.",
        }

    if not isinstance(video_crf, int) or video_crf < 0 or video_crf > 51:
        raise ValueError("FFmpeg CRF must be an integer between 0 and 51")

    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=False)
    completed = False
    try:
        ffmpeg = _ffmpeg_executable()
        for event in events:
            clip_path = os.path.join(output_dir, event["filename"])
            _extract_clip(ffmpeg, video_path, clip_path, event, video_crf)
            _create_thumbnail(clip_path, os.path.join(output_dir, event["thumbnail_filename"]))
        archive_path = os.path.join(output_dir, "anomaly_clips.zip")
        with zipfile.ZipFile(
            archive_path,
            mode="w",
            compression=zipfile.ZIP_STORED,
        ) as archive:
            for event in events:
                archive.write(
                    os.path.join(output_dir, event["filename"]),
                    arcname=event["filename"],
                )
        completed = True
    finally:
        if not completed and os.path.isdir(output_dir):
            shutil.rmtree(output_dir)

    return {
        "enabled": True,
        "available": True,
        "event_count": len(events),
        "events": events,
        "archive_available": True,
        "archive_filename": "anomaly_clips.zip",
        "message": "Generated {} anomaly clip{} from threshold-crossing model segments.".format(
            len(events),
            "" if len(events) == 1 else "s",
        ),
    }


def _extract_clip(ffmpeg, video_path, output_path, event, video_crf):
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-accurate_seek",
        "-ss",
        "{:.6f}".format(event["clip_start_seconds"]),
        "-i",
        video_path,
        "-t",
        "{:.6f}".format(event["clip_duration_seconds"]),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(video_crf),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        output_path,
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if result.returncode != 0:
        logger.error(
            "FFmpeg failed to extract %s: %s",
            event["event_id"],
            result.stderr.strip(),
        )
        raise RuntimeError(
            "FFmpeg could not create anomaly clip {}".format(event["event_id"])
        )
    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError(
            "FFmpeg produced an empty anomaly clip {}".format(event["event_id"])
        )


def _create_thumbnail(video_path, thumbnail_path):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not decode generated anomaly clip for thumbnail")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
        has_frame, frame = capture.read()
        if not has_frame or frame is None:
            raise RuntimeError("Generated anomaly clip contains no thumbnail frame")
        height, width = frame.shape[:2]
        if width > 640:
            target_height = max(1, int(height * 640 / width))
            frame = cv2.resize(frame, (640, target_height), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(thumbnail_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise OSError("Could not save anomaly clip thumbnail")
    finally:
        capture.release()


def _format_timestamp(seconds):
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, whole_seconds = divmod(remainder, 60)
    if hours:
        return "{:02d}:{:02d}:{:02d}".format(hours, minutes, whole_seconds)
    return "{:02d}:{:02d}".format(minutes, whole_seconds)
