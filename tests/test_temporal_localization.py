import hashlib
import json

import cv2
import numpy as np
import pytest

from backend.services.incident_report_service import (
    build_incident_report,
    write_incident_report,
)
from backend.services.temporal_localization_service import (
    extract_evidence_frames,
    localize_anomalies,
)


def _write_video(path, frame_count=32, fps=8, resolution=(48, 32)):
    width, height = resolution
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoding is unavailable")
    for frame_index in range(frame_count):
        writer.write(
            np.full(
                (height, width, 3),
                (frame_index * 7) % 256,
                dtype=np.uint8,
            )
        )
    writer.release()
    return path


def test_localization_maps_model_scores_to_merged_segment_intervals():
    scores = np.zeros(32)
    scores[[3, 5]] = [0.6, 0.9]

    localization = localize_anomalies(
        scores,
        threshold=0.5,
        is_anomaly=True,
        duration=32,
        config={
            "TEMPORAL_LOCALIZATION_MERGE_TOLERANCE_SECONDS": 1.0,
            "TEMPORAL_LOCALIZATION_MINIMUM_DURATION_SECONDS": 0.0,
        },
    )

    assert localization["segment_count"] == 32
    assert localization["timestamp_resolution_seconds"] == 1
    assert len(localization["intervals"]) == 1
    interval = localization["intervals"][0]
    assert interval["segment_indexes"] == [3, 5]
    assert interval["start_seconds"] == 3
    assert interval["end_seconds"] == 6
    assert interval["duration_seconds"] == 3
    assert interval["maximum_score"] == pytest.approx(0.9)
    assert "not frame-accurate" in " ".join(localization["limitations"])


def test_localization_uses_existing_threshold_and_duration_rules():
    scores = np.zeros(32)
    scores[2] = 0.7

    at_threshold = localize_anomalies(
        scores,
        threshold=0.7,
        is_anomaly=True,
        duration=32,
    )
    filtered = localize_anomalies(
        scores,
        threshold=0.7,
        is_anomaly=True,
        duration=32,
        config={"TEMPORAL_LOCALIZATION_MINIMUM_DURATION_SECONDS": 2.0},
    )
    normal = localize_anomalies(scores, 0.5, False, 32)

    assert len(at_threshold["intervals"]) == 1
    assert filtered["intervals"] == []
    assert normal["intervals"] == []
    assert at_threshold["threshold"] == 0.7


def test_evidence_frames_are_timestamped_deduplicated_and_bounded(tmp_path):
    video_path = _write_video(tmp_path / "source.mp4")
    video_digest = hashlib.sha256(video_path.read_bytes()).hexdigest()
    scores = np.zeros(32)
    scores[8:11] = [0.6, 0.9, 0.7]
    localization = localize_anomalies(scores, 0.5, True, 4)
    output_dir = tmp_path / "evidence"

    evidence = extract_evidence_frames(
        str(video_path),
        localization,
        scores,
        str(output_dir),
        config={
            "TEMPORAL_EVIDENCE_MAX_FRAMES": 2,
            "TEMPORAL_EVIDENCE_JPEG_QUALITY": 91,
        },
    )

    frames = evidence["frames"]
    assert evidence["frame_count"] == 2
    assert evidence["source_frame_count"] == 32
    assert evidence["jpeg_quality"] == 91
    assert len({frame["frame_index"] for frame in frames}) == 2
    assert len({frame["filename"] for frame in frames}) == 2
    assert all((output_dir / frame["filename"]).is_file() for frame in frames)
    assert frames[0]["timestamp_seconds"] == pytest.approx(
        frames[0]["frame_index"] / 8
    )
    assert hashlib.sha256(video_path.read_bytes()).hexdigest() == video_digest


def test_evidence_extraction_handles_short_videos_and_rejects_corrupt_media(tmp_path):
    short_video = _write_video(tmp_path / "short.mp4", frame_count=2, fps=8)
    scores = np.zeros(32)
    scores[-1] = 0.9
    localization = localize_anomalies(scores, 0.5, True, 0.25)
    evidence = extract_evidence_frames(
        str(short_video),
        localization,
        scores,
        str(tmp_path / "short-evidence"),
    )
    assert evidence["source_frame_count"] == 2
    assert evidence["frames"][0]["frame_index"] == 1

    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"not a decodable video")
    corrupt_localization = localize_anomalies(scores, 0.5, True, 1)
    output_dir = tmp_path / "corrupt-evidence"
    with pytest.raises(ValueError, match="could not decode|missing or invalid"):
        extract_evidence_frames(
            str(corrupt_path),
            corrupt_localization,
            scores,
            str(output_dir),
        )
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("frame_count", "fps", "resolution"),
    [(40, 5, (64, 40)), (60, 30, (40, 64))],
)
def test_evidence_timestamps_follow_fps_and_source_resolution(
    tmp_path,
    frame_count,
    fps,
    resolution,
):
    video_path = _write_video(
        tmp_path / "varying-source.mp4",
        frame_count=frame_count,
        fps=fps,
        resolution=resolution,
    )
    scores = np.zeros(32)
    scores[10] = 0.9
    duration = frame_count / fps
    localization = localize_anomalies(scores, 0.5, True, duration)
    evidence = extract_evidence_frames(
        str(video_path),
        localization,
        scores,
        str(tmp_path / "varying-evidence"),
    )
    frame = evidence["frames"][0]
    decoded = cv2.imread(
        str(tmp_path / "varying-evidence" / frame["filename"]),
    )

    assert frame["timestamp_seconds"] == pytest.approx(
        frame["frame_index"] / fps,
        abs=0.0005,
    )
    assert frame["timestamp_seconds"] <= duration
    assert decoded.shape[:2] == (resolution[1], resolution[0])


def test_long_video_evidence_sampling_stays_within_source_duration(tmp_path):
    frame_count = 600
    fps = 2
    duration = frame_count / fps
    video_path = _write_video(
        tmp_path / "long-source.mp4",
        frame_count=frame_count,
        fps=fps,
    )
    scores = np.zeros(32)
    scores[-1] = 0.9
    localization = localize_anomalies(scores, 0.5, True, duration)
    evidence = extract_evidence_frames(
        str(video_path),
        localization,
        scores,
        str(tmp_path / "long-evidence"),
    )
    frame = evidence["frames"][0]

    assert duration == 300
    assert frame["frame_index"] < frame_count
    assert frame["timestamp_seconds"] == pytest.approx(
        frame["frame_index"] / fps,
        abs=0.0005,
    )
    assert localization["intervals"][0]["end_seconds"] <= duration
    assert cv2.imread(
        str(tmp_path / "long-evidence" / frame["filename"]),
    ) is not None


def test_incident_report_is_json_safe_and_records_limitations(tmp_path):
    scores = [0.1] * 32
    scores[7] = 0.8
    result = {
        "status": "abnormal",
        "is_anomaly": True,
        "anomaly_score": 0.8,
        "threshold": 0.5,
        "scores": scores,
        "temporal_localization": {
            "available": True,
            "method": "smoothed C3D/binary-detector segment scores",
            "segment_count": 32,
            "timestamp_resolution_seconds": 0.25,
            "intervals": [],
            "limitations": ["Segment-level estimate."],
        },
        "event_classification": {
            "status": "unclassified",
            "event_category": None,
            "confidence": None,
            "model_version": None,
            "dataset_versions": {},
            "confidence_is_calibrated": False,
        },
        "evidence": {"available": True, "source_frame_count": 80, "frames": []},
        "incident_explanations": [],
        "processing_seconds": 2.5,
    }

    report = build_incident_report(
        job_id="sample-job",
        filename="sample.mp4",
        video_metadata={
            "duration": 10,
            "fps": 8,
            "width": 48,
            "height": 32,
        },
        result=result,
        model_checkpoints={
            "c3d": r"C:\models\c3d.pickle",
            "anomaly_detector": r"C:\models\detector.pt",
        },
        processing_started_at="2026-12-06T00:00:00+00:00",
        processing_completed_at="2026-12-06T00:00:02+00:00",
    )
    report_path = write_incident_report(report, tmp_path / "incident_report.json")
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved_report["video"]["frame_count"] == 80
    assert saved_report["analysis_id"] == "sample-job"
    assert saved_report["analysis_date"] == "2026-12-06T00:00:02+00:00"
    assert saved_report["anomaly"]["peak_observed_score"] == 0.8
    assert saved_report["anomaly"]["mean_segment_score"] == pytest.approx(0.121875)
    assert saved_report["anomaly"]["detected_interval_count"] == 0
    assert "requires human review" in saved_report["human_review_disclaimer"]
    assert saved_report["anomaly"]["segment_scores"] == scores
    assert saved_report["model_versions"]["c3d"]["checkpoint"] == "c3d.pickle"
    assert "not calibrated probabilities" in " ".join(
        saved_report["limitations_and_uncertainty"]
    )

    result_without_scores = dict(result, scores=[])
    empty_score_report = build_incident_report(
        job_id="sample-job",
        filename="sample.mp4",
        video_metadata={
            "duration": 10,
            "fps": 8,
            "width": 48,
            "height": 32,
        },
        result=result_without_scores,
        model_checkpoints={},
        processing_started_at="2026-12-06T00:00:00+00:00",
        processing_completed_at="2026-12-06T00:00:02+00:00",
    )
    assert empty_score_report["anomaly"]["mean_segment_score"] is None
