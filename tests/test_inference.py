import importlib.util
import shutil
import subprocess

import cv2
import numpy as np
import pytest
import torch

import backend.inference as inference
from feature_extractor import to_segments
from network.anomaly_detector_model import AnomalyDetector
from network.anomaly_detector_model import RegularizedLoss, custom_objective
from network.TorchUtils import TorchModel


@pytest.fixture
def synthetic_video(tmp_path):
    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (32, 24),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoding is unavailable")
    for frame_index in range(20):
        frame = np.full((24, 32, 3), frame_index * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path


def test_video_metadata_and_upload_validation(synthetic_video):
    metadata = inference.validate_video(str(synthetic_video))
    assert metadata == {
        "fps": 8.0,
        "width": 32,
        "height": 24,
        "frame_count": 20,
        "duration": 2.5,
    }


def test_rejects_unsupported_corrupt_and_oversized_videos(tmp_path, synthetic_video):
    unsupported = tmp_path / "video.txt"
    unsupported.write_text("not a video")
    with pytest.raises(ValueError, match="Unsupported"):
        inference.validate_video(str(unsupported))

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_text("not a video")
    with pytest.raises(ValueError, match="open|invalid|missing"):
        inference.validate_video(str(corrupt))

    with pytest.raises(ValueError, match="200 MB"):
        inference.validate_video(str(synthetic_video), max_size_bytes=1)


def test_clip_extraction_preserves_order_and_pads_tail(synthetic_video):
    clips = list(inference.iter_video_clips(str(synthetic_video), clip_length=16))
    assert len(clips) == 2
    assert clips[0].shape == (16, 24, 32, 3)
    assert clips[1].shape == (16, 24, 32, 3)
    assert clips[0][0, :, :, 0].mean() < clips[0][-1, :, :, 0].mean()
    assert np.array_equal(clips[1][-1], clips[1][-2])


def test_predict_video_returns_finite_segment_scores(synthetic_video, monkeypatch):
    class FakeC3D:
        def __call__(self, batch):
            assert batch.shape[0] == 1
            return torch.ones((1, 4096), dtype=torch.float32)

    class FakeDetector:
        def model(self, features):
            assert features.shape == (32, 4096)
            return torch.full((32, 1), 0.02)

    monkeypatch.setattr(inference, "build_transforms", lambda mode: lambda clip: clip.permute(3, 0, 1, 2).float())
    monkeypatch.setattr(inference, "DEVICE", torch.device("cpu"))
    scores = inference.predict_video(str(synthetic_video), FakeC3D(), FakeDetector())
    assert scores.shape == (32,)
    assert np.isfinite(scores).all()


def test_predict_video_rejects_invalid_c3d_output(synthetic_video, monkeypatch):
    class InvalidC3D:
        def __call__(self, batch):
            return torch.ones((1, 3))

    monkeypatch.setattr(inference, "build_transforms", lambda mode: lambda clip: clip.permute(3, 0, 1, 2).float())
    with pytest.raises(ValueError, match="4,096"):
        inference.predict_video(str(synthetic_video), InvalidC3D(), object())


def test_anomaly_detector_torch_wrapper_is_callable():
    model = TorchModel(AnomalyDetector())
    output = model(torch.zeros((1, 32, 4096)))
    assert output.shape == (1, 32, 1)


def test_analyze_scores_handles_short_and_invalid_inputs():
    scores, threshold, anomaly = inference.analyze_scores([0.01])
    assert scores.shape == (1,)
    assert threshold >= inference.ABS_MIN_THRESHOLD
    assert anomaly is False

    with pytest.raises(ValueError, match="non-empty finite"):
        inference.analyze_scores([])
    with pytest.raises(ValueError, match="non-empty finite"):
        inference.analyze_scores([float("nan")])


def test_threshold_classification_detects_sustained_high_scores():
    scores = np.full(32, 0.01)
    scores[8:18] = 0.9
    smoothed, threshold, is_anomaly = inference.analyze_scores(scores)
    assert len(smoothed) == 32
    assert threshold == inference.ENTRY_THRESHOLD_CAP
    assert is_anomaly is True


def test_segment_normalization_handles_zero_vectors():
    segments = np.asarray(to_segments(np.zeros((2, 4), dtype=np.float32), num=3))
    assert segments.shape == (3, 4)
    assert np.isfinite(segments).all()
    assert np.count_nonzero(segments) == 0

    with pytest.raises(ValueError, match="non-empty 2D"):
        to_segments(np.empty((0, 4)))


def test_torch_model_trains_evaluates_saves_and_reloads(tmp_path):
    features = torch.randn(2, 3, 4)
    labels = torch.tensor([0, 1])
    data_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(features, labels),
        batch_size=2,
    )
    model = TorchModel(AnomalyDetector(input_dim=4))
    criterion = RegularizedLoss(model.model, custom_objective)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    model.fit(
        train_iter=data_loader,
        criterion=criterion,
        optimizer=optimizer,
        eval_iter=data_loader,
        epochs=1,
        save_every=1,
        evaluate_every=1,
        network_model_path_base=str(tmp_path),
    )

    checkpoint_path = tmp_path / "epoch_1.pt"
    assert checkpoint_path.is_file()
    epoch, restored = TorchModel.load_model(str(checkpoint_path))
    assert epoch == 1
    assert restored(features).shape == (2, 3, 1)


def test_generates_playable_annotated_video(synthetic_video, tmp_path):
    output_path = tmp_path / "annotated.mp4"
    result_path = inference.generate_video_frames(
        str(synthetic_video),
        str(output_path),
        np.full(32, 0.9),
        threshold=0.1,
        is_anomaly=True,
    )
    metadata = inference.validate_video(result_path)
    assert metadata["frame_count"] == 20
    assert metadata["width"] == 32


def test_missing_model_file_is_reported(monkeypatch, tmp_path):
    missing = tmp_path / "missing.pickle"
    monkeypatch.setattr(inference, "C3D_WEIGHTS_PATH", str(missing))
    with pytest.raises(FileNotFoundError, match="Required model"):
        inference.load_models()


def test_missing_c3d_weights_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        inference.C3D(pretrained=str(tmp_path / "missing.pickle"))


def test_ffmpeg_failure_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(inference.shutil, "which", lambda binary: binary)

    class FailedProcess:
        returncode = 1
        stderr = "synthetic ffmpeg failure"

    monkeypatch.setattr(inference.subprocess, "run", lambda *args, **kwargs: FailedProcess())
    with pytest.raises(RuntimeError, match="synthetic ffmpeg failure"):
        inference.ffmpeg_encode_video(
            "annotated.mp4",
            str(tmp_path / "output.mp4"),
            with_alarm=False,
        )


def test_real_detector_checkpoint_loads_when_available():
    if not inference.os.path.isfile(inference.DETECTOR_WEIGHTS_PATH):
        pytest.skip("Detector checkpoint is not present in this checkout")
    _, model = TorchModel.load_model(inference.DETECTOR_WEIGHTS_PATH)
    assert isinstance(model.model, AnomalyDetector)
    assert model.model.fc1.in_features == 4096


def test_real_c3d_weights_load_when_available():
    if not inference.os.path.isfile(inference.C3D_WEIGHTS_PATH):
        pytest.skip("C3D weights are not present in this checkout")
    model = inference.C3D(pretrained=inference.C3D_WEIGHTS_PATH).eval()
    with torch.no_grad():
        features = model(torch.zeros((1, 3, 16, 112, 112)))
    assert features.shape == (1, 4096)
    assert torch.isfinite(features).all()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None,
    reason="FFmpeg is not installed",
)
def test_ffmpeg_encodes_video_and_preserves_no_audio_input(synthetic_video, tmp_path):
    annotated_path = tmp_path / "annotated.mp4"
    generated_path = inference.generate_video_frames(
        str(synthetic_video),
        str(annotated_path),
        np.zeros(32),
        threshold=0.1,
        is_anomaly=False,
    )
    output_path = tmp_path / "encoded.mp4"
    inference.ffmpeg_encode_video(
        generated_path,
        str(output_path),
        with_alarm=False,
        original_video=str(synthetic_video),
    )
    assert inference.validate_video(str(output_path))["frame_count"] == 20


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None,
    reason="FFmpeg is not installed",
)
def test_ffmpeg_adds_alarm_to_anomaly_video(synthetic_video, tmp_path):
    annotated_path = tmp_path / "annotated.mp4"
    generated_path = inference.generate_video_frames(
        str(synthetic_video),
        str(annotated_path),
        np.full(32, 0.9),
        threshold=0.1,
        is_anomaly=True,
    )
    output_path = tmp_path / "with-alarm.mp4"
    inference.ffmpeg_encode_video(
        generated_path,
        str(output_path),
        with_alarm=True,
        original_video=str(synthetic_video),
    )
    assert inference.validate_video(str(output_path))["frame_count"] == 20
    assert inference._video_has_audio(str(output_path))


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None,
    reason="FFmpeg is not installed",
)
def test_ffmpeg_preserves_and_mixes_source_audio(synthetic_video, tmp_path):
    source_with_audio = tmp_path / "source-with-audio.mp4"
    subprocess.run(
        [
            inference._ffmpeg_executable(),
            "-y",
            "-i",
            str(synthetic_video),
            "-i",
            inference.ALARM_SOUND_PATH,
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
    annotated_path = tmp_path / "annotated.mp4"
    inference.generate_video_frames(
        str(source_with_audio),
        str(annotated_path),
        np.full(32, 0.9),
        threshold=0.1,
        is_anomaly=True,
    )

    preserved_path = tmp_path / "preserved-audio.mp4"
    inference.ffmpeg_encode_video(
        str(annotated_path),
        str(preserved_path),
        with_alarm=False,
        original_video=str(source_with_audio),
    )
    assert inference._video_has_audio(str(preserved_path))

    mixed_path = tmp_path / "mixed-audio.mp4"
    inference.ffmpeg_encode_video(
        str(annotated_path),
        str(mixed_path),
        with_alarm=True,
        original_video=str(source_with_audio),
    )
    assert inference._video_has_audio(str(mixed_path))


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None,
    reason="FFmpeg is not installed",
)
def test_full_pipeline_preserves_source_and_cleans_intermediate_video(
    synthetic_video, tmp_path, monkeypatch
):
    class FakeC3D:
        pass

    class FakeDetector:
        pass

    source_before = synthetic_video.read_bytes()
    monkeypatch.setattr(inference, "load_models", lambda: (FakeC3D(), FakeDetector()))
    monkeypatch.setattr(inference, "predict_video", lambda *args: np.full(32, 0.01))
    output_path = tmp_path / "pipeline-output.mp4"

    scores, threshold, is_anomaly, result_path = inference.full_video_pipeline(
        str(synthetic_video),
        output_video=str(output_path),
    )

    assert len(scores) == 32
    assert threshold >= inference.ABS_MIN_THRESHOLD
    assert is_anomaly is False
    assert result_path == str(output_path)
    assert synthetic_video.read_bytes() == source_before
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "pipeline-output.mp4",
        "synthetic.mp4",
    ]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None,
    reason="FFmpeg is not installed",
)
def test_full_pipeline_cleans_temporary_files_when_ffmpeg_fails(
    synthetic_video, tmp_path, monkeypatch
):
    real_mkstemp = inference.tempfile.mkstemp

    def create_temp_file(suffix, prefix):
        return real_mkstemp(suffix=suffix, prefix=prefix, dir=str(tmp_path))

    monkeypatch.setattr(inference.tempfile, "mkstemp", create_temp_file)
    monkeypatch.setattr(inference, "load_models", lambda: (object(), object()))
    monkeypatch.setattr(inference, "predict_video", lambda *args: np.full(32, 0.01))

    def fail_encoding(*args, **kwargs):
        raise RuntimeError("expected encoding error")

    monkeypatch.setattr(inference, "ffmpeg_encode_video", fail_encoding)
    with pytest.raises(RuntimeError, match="expected encoding error"):
        inference.full_video_pipeline(str(synthetic_video))

    assert list(tmp_path.iterdir()) == [synthetic_video]
