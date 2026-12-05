import zipfile

import cv2
import numpy as np
import pytest

from backend.inference import (
    ALARM_SOUND_PATH,
    _ffmpeg_executable,
    _video_has_audio,
    validate_video,
)
from backend.services.anomaly_clip_service import (
    build_anomaly_events,
    generate_anomaly_clips,
)


def test_groups_consecutive_segments_and_keeps_separate_events():
    scores = np.zeros(32)
    scores[2:4] = [0.7, 0.9]
    scores[8:10] = [0.6, 0.8]

    events = build_anomaly_events(
        scores,
        threshold=0.5,
        is_anomaly=True,
        duration=320,
        merge_tolerance_seconds=1,
        minimum_duration_seconds=15,
        padding_seconds=5,
        original_filename="source.mp4",
    )

    assert len(events) == 2
    assert events[0]["event_id"] == "anomaly_001"
    assert events[0]["segment_indexes"] == [2, 3]
    assert events[0]["start_seconds"] == 20
    assert events[0]["end_seconds"] == 40
    assert events[0]["clip_start_seconds"] == 15
    assert events[0]["clip_end_seconds"] == 45
    assert events[0]["maximum_score"] == pytest.approx(0.9)
    assert events[0]["average_score"] == pytest.approx(0.8)
    assert events[0]["threshold"] == pytest.approx(0.5)
    assert events[0]["contributing_segments"] == 2
    assert events[0]["original_filename"] == "source.mp4"
    assert events[1]["event_id"] == "anomaly_002"


def test_temporal_tolerance_merges_groups_across_a_below_threshold_segment():
    scores = np.zeros(32)
    scores[[4, 6]] = [0.7, 0.9]

    events = build_anomaly_events(
        scores,
        threshold=0.5,
        is_anomaly=True,
        duration=32,
        merge_tolerance_seconds=1,
        minimum_duration_seconds=0,
        padding_seconds=0,
    )

    assert len(events) == 1
    assert events[0]["segment_indexes"] == [4, 6]
    assert events[0]["start_seconds"] == 4
    assert events[0]["end_seconds"] == 7
    assert events[0]["duration_seconds"] == 3


def test_minimum_duration_and_padding_are_clamped_at_video_boundaries():
    scores = np.zeros(32)
    scores[0] = 0.8
    scores[-1] = 0.9

    filtered = build_anomaly_events(
        scores,
        threshold=0.5,
        is_anomaly=True,
        duration=32,
        minimum_duration_seconds=2,
        padding_seconds=10,
    )
    assert filtered == []

    events = build_anomaly_events(
        scores,
        threshold=0.5,
        is_anomaly=True,
        duration=32,
        minimum_duration_seconds=0,
        padding_seconds=10,
    )
    assert events[0]["clip_start_seconds"] == 0
    assert events[-1]["clip_end_seconds"] == 32


def test_overlapping_padded_clips_merge_without_duplicate_events():
    scores = np.zeros(32)
    scores[[1, 4]] = [0.6, 0.9]

    events = build_anomaly_events(
        scores,
        threshold=0.5,
        is_anomaly=True,
        duration=32,
        merge_tolerance_seconds=0,
        minimum_duration_seconds=0,
        padding_seconds=2,
    )

    assert len(events) == 1
    assert events[0]["segment_indexes"] == [1, 4]
    assert events[0]["start_seconds"] == 1
    assert events[0]["end_seconds"] == 5
    assert events[0]["clip_start_seconds"] == 0
    assert events[0]["clip_end_seconds"] == 7


def test_normal_video_does_not_create_anomaly_events():
    events = build_anomaly_events(
        np.full(32, 0.9),
        threshold=0.5,
        is_anomaly=False,
        duration=32,
    )
    assert events == []


def test_normal_video_does_not_create_clip_files(tmp_path):
    output_dir = tmp_path / "empty-clips"
    result = generate_anomaly_clips(
        "unused-video.mp4",
        str(output_dir),
        np.full(32, 0.01),
        threshold=0.5,
        is_anomaly=False,
        duration=32,
        original_filename="normal.mp4",
    )
    assert result["event_count"] == 0
    assert result["events"] == []
    assert result["archive_available"] is False
    assert not output_dir.exists()


@pytest.fixture
def synthetic_video(tmp_path):
    video_path = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (80, 64),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoding is unavailable")
    for frame_index in range(32):
        frame = np.full((64, 80, 3), frame_index * 6, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path


def _scores_for_event():
    scores = np.zeros(32)
    scores[8:12] = [0.6, 0.8, 0.9, 0.7]
    return scores


def test_ffmpeg_generates_playable_padded_clip_without_audio(synthetic_video, tmp_path):
    output_dir = tmp_path / "clips"
    result = generate_anomaly_clips(
        str(synthetic_video),
        str(output_dir),
        _scores_for_event(),
        threshold=0.5,
        is_anomaly=True,
        duration=4,
        original_filename="source.mp4",
        merge_tolerance_seconds=0,
        minimum_duration_seconds=0.1,
        padding_seconds=0.5,
    )

    event = result["events"][0]
    clip_path = output_dir / event["filename"]
    metadata = validate_video(str(clip_path))
    assert result["event_count"] == 1
    assert event["start_seconds"] == 1
    assert event["end_seconds"] == 1.5
    assert event["clip_start_seconds"] == 0.5
    assert event["clip_end_seconds"] == 2
    assert metadata["width"] == 80
    assert metadata["height"] == 64
    assert metadata["duration"] == pytest.approx(1.5, abs=0.2)
    assert (output_dir / event["thumbnail_filename"]).is_file()
    assert not _video_has_audio(str(clip_path))
    with zipfile.ZipFile(output_dir / "anomaly_clips.zip") as archive:
        assert archive.namelist() == [event["filename"]]

    source = cv2.VideoCapture(str(synthetic_video))
    source.set(cv2.CAP_PROP_POS_FRAMES, 4)
    _, expected_frame = source.read()
    source.release()
    clip = cv2.VideoCapture(str(clip_path))
    _, first_frame = clip.read()
    clip.release()
    assert abs(float(first_frame.mean()) - float(expected_frame.mean())) < 12


def test_ffmpeg_preserves_available_audio(synthetic_video, tmp_path):
    source_with_audio = tmp_path / "source-with-audio.mp4"
    import subprocess

    subprocess.run(
        [
            _ffmpeg_executable(),
            "-y",
            "-i",
            str(synthetic_video),
            "-i",
            ALARM_SOUND_PATH,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(source_with_audio),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    output_dir = tmp_path / "audio-clips"
    result = generate_anomaly_clips(
        str(source_with_audio),
        str(output_dir),
        _scores_for_event(),
        threshold=0.5,
        is_anomaly=True,
        duration=4,
        original_filename="source-with-audio.mp4",
        merge_tolerance_seconds=0,
        minimum_duration_seconds=0.1,
        padding_seconds=0.5,
    )

    clip_path = output_dir / result["events"][0]["filename"]
    assert _video_has_audio(str(source_with_audio))
    assert _video_has_audio(str(clip_path))
    assert validate_video(str(clip_path))["duration"] == pytest.approx(1.5, abs=0.2)
