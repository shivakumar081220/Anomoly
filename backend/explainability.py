import cv2
import numpy as np
import torch


def segment_clip_ranges(clip_count, segment_count=32):
    if clip_count <= 0 or segment_count <= 0:
        raise ValueError("Clip and segment counts must be positive")
    boundaries = np.round(
        np.linspace(0, clip_count - 1, num=segment_count + 1)
    ).astype(int)
    ranges = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start == end:
            ranges.append((int(start), int(start) + 1))
        else:
            ranges.append((int(start), int(end)))
    return ranges


def differentiable_segment_features(clip_features, segment_count=32):
    if clip_features.ndim != 2 or clip_features.shape[0] == 0:
        raise ValueError("Expected a non-empty matrix of clip features")

    segments = []
    for start, end in segment_clip_ranges(clip_features.shape[0], segment_count):
        mean_feature = clip_features[start:end].mean(dim=0)
        norm = torch.linalg.vector_norm(mean_feature)
        if bool(norm.detach() > 0):
            mean_feature = mean_feature / norm
        segments.append(mean_feature)
    return torch.stack(segments, dim=0)


def feature_gradients_for_segments(clip_features, detector, segment_indexes):
    features = torch.as_tensor(
        np.asarray(clip_features, dtype=np.float32),
        dtype=torch.float32,
        device=next(detector.parameters()).device,
    ).detach().requires_grad_(True)
    segment_features = differentiable_segment_features(features)
    model = detector.model if hasattr(detector, "model") else detector
    was_training = model.training
    model.eval()
    try:
        output = model(segment_features.unsqueeze(0))
        if output.shape != (1, segment_features.shape[0], 1):
            raise ValueError("Anomaly detector returned an unsupported output shape")
        gradients_by_segment = {}
        indexes = list(dict.fromkeys(int(index) for index in segment_indexes))
        for position, segment_index in enumerate(indexes):
            if segment_index < 0 or segment_index >= segment_features.shape[0]:
                raise ValueError("Segment index is out of range")
            gradients = torch.autograd.grad(
                output[0, segment_index, 0],
                features,
                retain_graph=position < len(indexes) - 1,
            )[0]
            start, end = segment_clip_ranges(features.shape[0])[segment_index]
            gradients_by_segment[segment_index] = {
                "clip_start": start,
                "clip_end": end,
                "gradients": gradients[start:end].detach().cpu().numpy(),
            }
    finally:
        model.train(was_training)
    return gradients_by_segment


def feature_gradient_for_live_descriptor(feature_mean, detector):
    descriptor = np.asarray(feature_mean, dtype=np.float32)
    if descriptor.shape != (4096,) or not np.isfinite(descriptor).all():
        raise ValueError("Live attribution requires one finite 4,096-dimensional feature")

    model = detector.model if hasattr(detector, "model") else detector
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    feature = torch.as_tensor(
        descriptor.reshape(1, 4096),
        dtype=torch.float32,
        device=device,
    ).detach().requires_grad_(True)
    norm = torch.linalg.vector_norm(feature, dim=1, keepdim=True)
    normalized = torch.where(norm > 0, feature / norm.clamp_min(1e-12), feature)
    was_training = model.training
    model.eval()
    try:
        output = model(normalized.unsqueeze(1))
        if output.shape != (1, 1, 1) or not torch.isfinite(output).all():
            raise ValueError("Anomaly detector returned an unsupported live output")
        gradient = torch.autograd.grad(output[0, 0, 0], feature)[0][0]
    finally:
        model.train(was_training)
    if not torch.isfinite(gradient).all():
        raise ValueError("Anomaly detector returned invalid live attribution gradients")
    return gradient.detach().cpu().numpy()


def make_gradcam_overlay(c3d, clip, feature_gradient, frame_rgb):
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError("Grad-CAM requires an RGB source frame")
    parameters = list(c3d.parameters())
    if not parameters:
        raise ValueError("C3D model has no parameters")
    device = parameters[0].device
    activations = []

    def capture_activation(_module, _inputs, output):
        activations.append(output)

    hook = c3d.conv5b.register_forward_hook(capture_activation)
    was_training = c3d.training
    c3d.eval()
    try:
        from utils.utils import build_transforms

        transform = build_transforms("c3d")
        input_tensor = transform(torch.from_numpy(clip)).unsqueeze(0).to(device)
        with torch.enable_grad():
            output = c3d(input_tensor)
            if output.shape != (1, feature_gradient.shape[0]):
                raise ValueError("C3D feature output does not match the attribution gradient")
            if len(activations) != 1:
                raise ValueError("C3D conv5b activation could not be captured")
            objective = torch.sum(output[0] * feature_gradient.to(device))
            gradients = torch.autograd.grad(objective, activations[0])[0]
        weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = torch.relu((weights * activations[0]).sum(dim=1)).mean(dim=1)[0]
        cam = cam.detach().cpu().numpy()
    finally:
        hook.remove()
        c3d.train(was_training)

    if not np.isfinite(cam).all() or float(cam.max()) <= 0:
        return None
    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max - cam_min <= np.finfo(np.float32).eps:
        return None
    cam = (cam - cam_min) / (cam_max - cam_min)
    height, width = frame_rgb.shape[:2]
    heatmap = cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
    heatmap = np.clip(heatmap, 0.0, 1.0)
    color_map = cv2.applyColorMap(
        np.round(heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(frame_bgr, 0.58, color_map, 0.42, 0)
    if overlay.shape[:2] != frame_rgb.shape[:2]:
        raise RuntimeError("Grad-CAM overlay dimensions do not match the source frame")
    return overlay


def frame_segment_indexes(frame_count, segment_count=32):
    if frame_count <= 0 or segment_count <= 0:
        raise ValueError("Frame and segment counts must be positive")
    frames = np.arange(frame_count, dtype=np.int64)
    return np.minimum(frames * segment_count // frame_count, segment_count - 1)


def segment_frame_range(segment_index, frame_count, segment_count=32):
    if segment_index < 0 or segment_index >= segment_count or frame_count <= 0:
        raise ValueError("Segment index or frame count is invalid")
    start = (segment_index * frame_count + segment_count - 1) // segment_count
    end = ((segment_index + 1) * frame_count + segment_count - 1) // segment_count
    return min(start, frame_count), min(end, frame_count)


def describe_segment(score, threshold, segment_index, timestamp):
    margin = float(score) - float(threshold)
    if margin <= 0:
        return (
            "Segment {} at {} scored {:.5f}, below the {:.5f} threshold. "
            "It is not marked suspicious."
        ).format(segment_index + 1, timestamp, score, threshold)
    return (
        "Segment {} at {} scored {:.5f}, exceeding the {:.5f} threshold "
        "by {:.5f}. The highlighted Grad-CAM map shows relative C3D feature "
        "attribution; it does not identify an object or action."
    ).format(segment_index + 1, timestamp, score, threshold, margin)
