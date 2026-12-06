import cv2
import numpy as np
import pytest
import torch

from backend.inference import generate_video_frames, validate_video
from backend.services import activity_classification_service, object_detection_service


@pytest.fixture
def synthetic_video(tmp_path):
    path = tmp_path / "optional-models.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (32, 24),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoding is unavailable")
    for frame_index in range(20):
        writer.write(np.full((24, 32, 3), frame_index * 10, dtype=np.uint8))
    writer.release()
    return path


def test_object_detector_loads_local_state_and_caches_model(tmp_path, monkeypatch):
    from torchvision.models import detection

    calls = []

    def build_model(**_kwargs):
        calls.append(True)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(
        detection,
        "ssdlite320_mobilenet_v3_large",
        build_model,
    )
    weights_path = tmp_path / "ssdlite.pth"
    torch.save(torch.nn.Linear(1, 1).state_dict(), str(weights_path))
    object_detection_service._load_detector.cache_clear()
    try:
        first = object_detection_service._load_detector(
            str(weights_path),
            "cpu",
            0.4,
            0.3,
        )
        second = object_detection_service._load_detector(
            str(weights_path),
            "cpu",
            0.4,
            0.3,
        )
        assert first is second
        assert len(calls) == 1
        assert first[1][1] == "person"
        assert first[2] == "cpu"
        assert not first[0].training
    finally:
        object_detection_service._load_detector.cache_clear()


def test_object_detection_unavailable_does_not_fake_detections(synthetic_video):
    result = object_detection_service.detect_anomaly_frames(
        str(synthetic_video),
        [0.1] * 32,
        0.05,
        True,
        config={"OBJECT_DETECTION_WEIGHTS_PATH": ""},
    )
    assert result["status"] == "unavailable"
    assert result["detections"] == []


def test_anomaly_frame_sampling_and_full_video_option():
    scores = np.zeros(32)
    scores[16] = 0.8
    selected = object_detection_service.select_anomaly_frame_indices(
        scores,
        0.5,
        True,
        frame_count=20,
        fps=8,
        sample_fps=8,
    )
    assert selected == [10]
    assert object_detection_service.select_anomaly_frame_indices(
        scores,
        0.5,
        False,
        frame_count=20,
        fps=8,
    ) == []
    assert object_detection_service.select_anomaly_frame_indices(
        scores,
        0.5,
        False,
        frame_count=3,
        fps=8,
        all_frames=True,
    ) == [0, 1, 2]


def test_detection_timestamp_and_bbox_use_original_video_coordinates(
    synthetic_video,
    monkeypatch,
):
    class FakeDetector:
        def __call__(self, _images):
            return [
                {
                    "boxes": torch.tensor([[-5.0, 2.0, 40.0, 30.0]]),
                    "labels": torch.tensor([1]),
                    "scores": torch.tensor([0.91]),
                }
            ]

    monkeypatch.setattr(
        object_detection_service,
        "_detector_for_config",
        lambda _config: (FakeDetector(), ("background", "person"), "cpu"),
    )
    scores = np.zeros(32)
    scores[16] = 0.8
    result = object_detection_service.detect_anomaly_frames(
        str(synthetic_video),
        scores,
        0.5,
        True,
        config={
            "OBJECT_DETECTION_SAMPLE_FPS": 8,
            "OBJECT_DETECTION_CONFIDENCE_THRESHOLD": 0.5,
        },
    )
    assert result["status"] == "completed"
    assert result["frames_processed"] == 1
    frame = result["detections"][0]
    assert frame["frame_index"] == 10
    assert frame["timestamp"] == pytest.approx(1.25)
    assert frame["anomaly_associated"] is True
    assert frame["objects"] == [
        {
            "class_name": "person",
            "confidence": 0.91,
            "bbox": {"x1": 0, "y1": 2, "x2": 31, "y2": 23},
        }
    ]


def test_object_detector_batches_frames_without_making_anomaly_predictions(
    synthetic_video,
    monkeypatch,
):
    class BatchDetector:
        def __init__(self):
            self.batch_sizes = []

        def __call__(self, images):
            self.batch_sizes.append(len(images))
            return [
                {
                    "boxes": torch.empty((0, 4)),
                    "labels": torch.empty((0,), dtype=torch.int64),
                    "scores": torch.empty((0,)),
                }
                for _ in images
            ]

    detector = BatchDetector()
    monkeypatch.setattr(
        object_detection_service,
        "_detector_for_config",
        lambda _config: (detector, ("background", "person"), "cpu"),
    )
    result = object_detection_service.detect_anomaly_frames(
        str(synthetic_video),
        np.zeros(32),
        0.5,
        False,
        all_frames=True,
        config={"OBJECT_DETECTION_BATCH_SIZE": 4},
    )
    assert result["status"] == "completed"
    assert result["frames_processed"] == 20
    assert detector.batch_sizes == [4, 4, 4, 4, 4]
    assert all(not frame["anomaly_associated"] for frame in result["detections"])


def test_object_boxes_are_rendered_only_on_anomaly_associated_frames(
    synthetic_video,
    tmp_path,
):
    output = tmp_path / "annotated-frames.mp4"
    scores = np.zeros(32)
    scores[16] = 0.8
    detections = [
        {
            "frame_index": 0,
            "anomaly_associated": False,
            "objects": [
                {
                    "class_name": "person",
                    "confidence": 0.9,
                    "bbox": {"x1": 4, "y1": 4, "x2": 20, "y2": 20},
                }
            ],
        },
        {
            "frame_index": 10,
            "anomaly_associated": True,
            "objects": [
                {
                    "class_name": "person",
                    "confidence": 0.9,
                    "bbox": {"x1": 4, "y1": 4, "x2": 20, "y2": 20},
                }
            ],
        },
    ]
    generate_video_frames(
        str(synthetic_video),
        str(output),
        scores,
        0.5,
        True,
        object_detections=detections,
    )
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened()
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        _, normal_frame = capture.read()
        capture.set(cv2.CAP_PROP_POS_FRAMES, 10)
        _, anomalous_frame = capture.read()
    finally:
        capture.release()
    assert normal_frame[4, 12].mean() < 40
    assert anomalous_frame[4, 12, 0] > anomalous_frame[4, 12, 2] + 30


def test_activity_classifier_returns_published_label_for_selected_segment(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    class FakeClassifier:
        def __call__(self, batch):
            assert tuple(batch.shape) == (1, 3, 16, 112, 112)
            return torch.tensor([[0.0, 5.0, 0.0]])

    def fake_transforms(clip):
        assert tuple(clip.shape) == (16, 3, 24, 32)
        return torch.zeros(3, 16, 112, 112)

    monkeypatch.setattr(
        activity_classification_service,
        "_load_classifier",
        lambda *_args: (
            FakeClassifier(),
            ("running", "walking", "sitting"),
            fake_transforms,
            "cpu",
        ),
    )
    weights_path = tmp_path / "mc3.pth"
    weights_path.write_bytes(b"test fixture, loader is mocked")
    scores = np.zeros(32)
    scores[31] = 0.9
    result = activity_classification_service.classify_activity(
        str(synthetic_video),
        scores,
        0.5,
        True,
        config={
            "ACTIVITY_CLASSIFIER_WEIGHTS_PATH": str(weights_path),
            "ACTIVITY_CLASSIFIER_MIN_CONFIDENCE": 0.5,
        },
    )
    assert result["status"] == "classified"
    assert result["activity"] == "walking"
    assert result["confidence"] > 0.5
    assert result["confidence_is_calibrated"] is False
    assert result["segment_index"] == 31
    assert result["timestamp"] == pytest.approx(2.375)


def test_activity_classifier_marks_low_score_and_missing_weights_unclassified(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    class UniformClassifier:
        def __call__(self, _batch):
            return torch.zeros(1, 3)

    monkeypatch.setattr(
        activity_classification_service,
        "_load_classifier",
        lambda *_args: (
            UniformClassifier(),
            ("running", "walking", "sitting"),
            lambda _clip: torch.zeros(3, 16, 112, 112),
            "cpu",
        ),
    )
    weights_path = tmp_path / "mc3.pth"
    weights_path.write_bytes(b"test fixture, loader is mocked")
    scores = np.zeros(32)
    scores[16] = 0.9
    low_score = activity_classification_service.classify_activity(
        str(synthetic_video),
        scores,
        0.5,
        True,
        config={
            "ACTIVITY_CLASSIFIER_WEIGHTS_PATH": str(weights_path),
            "ACTIVITY_CLASSIFIER_MIN_CONFIDENCE": 0.5,
        },
    )
    assert low_score["status"] == "unclassified"
    assert low_score["activity"] is None
    assert low_score["confidence"] is None

    unavailable = activity_classification_service.classify_activity(
        str(synthetic_video),
        scores,
        0.5,
        True,
        config={"ACTIVITY_CLASSIFIER_WEIGHTS_PATH": ""},
    )
    assert unavailable["status"] == "unclassified"
    assert unavailable["activity"] is None
    assert unavailable["confidence"] is None


def test_corrupt_optional_checkpoints_are_reported_without_fake_results(
    synthetic_video,
    tmp_path,
):
    invalid_weights = tmp_path / "corrupt.pth"
    invalid_weights.write_bytes(b"not a Torch checkpoint")
    scores = np.full(32, 0.8)

    object_result = object_detection_service.detect_anomaly_frames(
        str(synthetic_video),
        scores,
        0.5,
        True,
        config={"OBJECT_DETECTION_WEIGHTS_PATH": str(invalid_weights)},
    )
    activity_result = activity_classification_service.classify_activity(
        str(synthetic_video),
        scores,
        0.5,
        True,
        config={
            "ACTIVITY_CLASSIFIER_WEIGHTS_PATH": str(invalid_weights),
        },
    )

    assert object_result["status"] == "unavailable"
    assert object_result["detections"] == []
    assert activity_result["status"] == "unclassified"
    assert activity_result["activity"] is None
    assert activity_result["confidence"] is None


def test_annotated_video_keeps_resolution_and_frame_rate(synthetic_video, tmp_path):
    output = tmp_path / "annotated.mp4"
    scores = np.zeros(32)
    scores[16] = 0.8
    detection_result = {
        "detections": [
            {
                "frame_index": 10,
                "anomaly_associated": True,
                "objects": [
                    {
                        "class_name": "person",
                        "confidence": 0.9,
                        "bbox": {"x1": 4, "y1": 4, "x2": 20, "y2": 20},
                    }
                ],
            }
        ]
    }
    object_detection_service.annotate_video(
        str(synthetic_video),
        str(output),
        scores,
        0.5,
        True,
        detection_result,
        {"TEMP_DIR": str(tmp_path / "temp")},
    )
    metadata = validate_video(str(output))
    assert metadata["width"] == 32
    assert metadata["height"] == 24
    assert metadata["fps"] == pytest.approx(8.0)
    assert metadata["frame_count"] == 20
