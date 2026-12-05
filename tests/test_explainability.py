import numpy as np
import pytest
import torch
from torch import nn

import backend.inference as inference_module
from backend.explainability import (
    differentiable_segment_features,
    frame_segment_indexes,
    make_gradcam_overlay,
    segment_frame_range,
)
from backend.inference import analyze_scores
from backend.services import explainability_service
from feature_extractor import to_segments


def test_differentiable_segments_match_production_segment_aggregation():
    features = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    tensor_features = torch.tensor(features, requires_grad=True)

    actual = differentiable_segment_features(tensor_features).detach().numpy()
    expected = np.asarray(to_segments(features), dtype=np.float32)

    assert actual.shape == (32, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_frame_score_mapping_matches_inference_frame_to_segment_rule():
    segment_indexes = frame_segment_indexes(frame_count=195)
    assert segment_indexes.shape == (195,)
    assert segment_indexes[0] == 0
    assert segment_indexes[-1] == 31

    for segment_index in range(32):
        start, end = segment_frame_range(segment_index, frame_count=195)
        assert np.all(segment_indexes[start:end] == segment_index)


def test_gradcam_overlay_preserves_source_frame_dimensions():
    class TinyC3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv5b = nn.Conv3d(3, 2, kernel_size=1, bias=False)
            with torch.no_grad():
                self.conv5b.weight[0, 0].fill_(1)
                self.conv5b.weight[1, 1].fill_(1)

        def forward(self, inputs):
            activation = torch.relu(self.conv5b(inputs))
            return activation.mean(dim=(2, 3, 4))

    c3d = TinyC3D().eval()
    y_values, x_values = np.mgrid[0:24, 0:32]
    frame = np.stack(
        (x_values * 7, y_values * 9, (x_values + y_values) * 4),
        axis=-1,
    ).clip(0, 255).astype(np.uint8)
    clip = np.repeat(frame[None, ...], 16, axis=0)

    overlay = make_gradcam_overlay(
        c3d,
        clip,
        torch.ones(2),
        frame,
    )

    assert overlay is not None
    assert overlay.shape == frame.shape


def test_explainability_artifacts_use_real_detector_scores_and_skip_normal_heatmaps(
    tmp_path,
    monkeypatch,
):
    class TinyDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4096, 1)
            with torch.no_grad():
                self.fc.weight.zero_()
                self.fc.weight[0, 0] = 20
                self.fc.bias.fill_(-1)

        def forward(self, inputs):
            return torch.sigmoid(self.fc(inputs))

    class TinyC3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv5b = nn.Conv3d(3, 4, kernel_size=1, bias=False)
            self.fc6 = nn.Linear(4, 4096)
            with torch.no_grad():
                self.conv5b.weight.zero_()
                self.conv5b.weight[0, 0].fill_(1)
                self.fc6.weight.zero_()
                self.fc6.weight[0, 0] = 1
                self.fc6.bias.zero_()

        def forward(self, inputs):
            activations = torch.relu(self.conv5b(inputs))
            pooled = activations.mean(dim=(2, 3, 4))
            return torch.relu(self.fc6(pooled))

    detector = TinyDetector().eval()
    c3d = TinyC3D().eval()
    monkeypatch.setattr(inference_module, "DEVICE", torch.device("cpu"))
    random = np.random.RandomState(4)
    clip_features = random.uniform(0.1, 1.0, size=(2, 4096)).astype(np.float32)
    clip = np.zeros((16, 24, 32, 3), dtype=np.uint8)
    clip[:, :, :, 0] = np.tile(np.arange(32, dtype=np.uint8), (16, 24, 1)) * 8
    metadata = {
        "fps": 8.0,
        "width": 32,
        "height": 24,
        "frame_count": 20,
        "duration": 2.5,
    }

    monkeypatch.setattr(explainability_service, "validate_video", lambda _path: metadata)
    monkeypatch.setattr(
        explainability_service,
        "extract_video_features",
        lambda _path, _c3d: clip_features,
    )
    monkeypatch.setattr(
        explainability_service,
        "iter_video_clips",
        lambda _path: iter((clip, clip)),
    )
    monkeypatch.setattr(
        explainability_service.explainability,
        "make_gradcam_overlay",
        lambda _c3d, _clip, _gradient, frame: np.zeros_like(frame),
    )

    raw_scores = inference_module.score_clip_features(clip_features, detector)
    scores, threshold, is_anomaly = analyze_scores(raw_scores)
    assert is_anomaly
    normal_detector = TinyDetector().eval()
    with torch.no_grad():
        normal_detector.fc.weight.zero_()
        normal_detector.fc.bias.fill_(-10)
    normal_scores, normal_threshold, normal_result = analyze_scores(
        inference_module.score_clip_features(clip_features, normal_detector)
    )

    def reject_redundant_score_pass(*_args):
        pytest.fail("Explainability must not rerun full no-grad detector scoring")

    monkeypatch.setattr(inference_module, "score_clip_features", reject_redundant_score_pass)
    explanation = explainability_service.create_explainability_artifacts(
        "unused-video.mp4",
        (c3d, detector),
        scores,
        threshold,
        is_anomaly,
        str(tmp_path),
    )

    assert explanation["available"] is True
    assert explanation["heatmap_count"] > 0
    assert explanation["frame_count"] == 20
    assert explanation["confidence"]["calibrated"] is False
    assert np.load(tmp_path / "frame_scores.npy").shape == (20,)
    assert all(
        segment["classified_suspicious"]
        for segment in explanation["segments"]
        if segment["heatmap"]
    )

    normal_explanation = explainability_service.create_explainability_artifacts(
        "unused-video.mp4",
        (c3d, normal_detector),
        normal_scores,
        normal_threshold,
        normal_result,
        str(tmp_path / "normal"),
    )
    assert normal_result is False
    assert normal_explanation["heatmap_count"] == 0
    assert not any(
        segment["classified_suspicious"]
        for segment in normal_explanation["segments"]
    )
