import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, auc, roc_curve
from tqdm import tqdm

from features_loader import FeaturesLoaderVal
from network.TorchUtils import TorchModel
from utils.utils import get_torch_device


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate video anomaly detection")
    parser.add_argument("--features_path", default="features", help="Path to extracted features")
    parser.add_argument("--annotation_path", default="Test_Annotation.txt", help="Path to annotations")
    parser.add_argument(
        "--model_path",
        default="exps/models/epoch_20000.pt",
        help="Path to the trained anomaly detector checkpoint",
    )
    return parser.parse_args(argv)


def expand_segment_scores(scores, frame_count):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Segment scores must be a non-empty finite sequence")
    if frame_count <= 0:
        raise ValueError("Frame count must be positive")

    frame_scores = np.empty(frame_count, dtype=np.float64)
    boundaries = np.linspace(0, frame_count, len(scores) + 1).round().astype(int)
    for index, score in enumerate(scores):
        frame_scores[boundaries[index]:boundaries[index + 1]] = score
    if boundaries[-2] == frame_count:
        frame_scores[-1] = scores[-1]
    return frame_scores


def main(argv=None):
    args = get_args(argv)
    device = get_torch_device()
    data_loader = FeaturesLoaderVal(
        features_path=args.features_path,
        annotation_path=args.annotation_path,
    )
    data_iter = torch.utils.data.DataLoader(
        data_loader,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = TorchModel.load_model(args.model_path)[1].to(device).eval()
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for features, anomaly_intervals, lengths in tqdm(data_iter):
            outputs = model(features.to(device)).squeeze(-1).cpu().numpy()
            for video_length, intervals, scores in zip(lengths, anomaly_intervals, outputs):
                video_length = int(video_length)
                target = np.zeros(video_length, dtype=np.uint8)
                for interval in intervals:
                    start, end = int(interval[0]), int(interval[1])
                    if start == -1:
                        continue
                    if start < 0 or end < start or end > video_length:
                        raise ValueError("Annotation contains an invalid anomaly frame interval")
                    target[start:end] = 1

                all_targets.append(target)
                all_predictions.append(expand_segment_scores(scores, video_length))

    if not all_targets:
        raise ValueError("No validation videos were evaluated")
    y_true = np.concatenate(all_targets)
    y_score = np.concatenate(all_predictions)
    if np.unique(y_true).size != 2:
        raise ValueError("ROC evaluation requires both normal and anomalous frames")

    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_score, pos_label=1)
    roc_auc = auc(false_positive_rate, true_positive_rate)
    plt.figure()
    plt.plot(
        false_positive_rate,
        true_positive_rate,
        color="darkorange",
        linewidth=2,
        label="ROC curve (area = {:.2f})".format(roc_auc),
    )
    plt.plot([0, 1], [0, 1], color="navy", linewidth=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.show()
    plt.close()
    print("ROC curve (area = {:.2f})".format(roc_auc))
    print("Accuracy:", accuracy_score(y_true, np.rint(y_score)))


if __name__ == "__main__":
    main()
