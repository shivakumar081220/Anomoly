"""Pick an anomaly threshold from labeled videos.

Usage:
    python calibrate_threshold.py --normal DIR --anomaly DIR [--out report.json]

Each video is scored with the production pipeline (backend.inference). The
video-level statistic is the maximum smoothed segment score. The reported
threshold maximises Youden's J (TPR - FPR) on that statistic.
"""
import argparse
import json
import os
import sys

import numpy as np

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpeg4", ".mpg"}


def list_videos(folder):
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in VIDEO_EXTENSIONS
    )


def choose_threshold(normal_scores, anomaly_scores):
    """Return (threshold, auc, tpr, fpr) maximising Youden's J.

    A video is called anomalous when its statistic is >= threshold.
    """
    normal = np.asarray(normal_scores, dtype=float)
    anomaly = np.asarray(anomaly_scores, dtype=float)
    if normal.size == 0 or anomaly.size == 0:
        raise ValueError("Need at least one normal and one anomalous video")
    candidates = np.unique(np.concatenate([normal, anomaly]))
    best = None
    for t in candidates:
        tpr = float(np.mean(anomaly >= t))
        fpr = float(np.mean(normal >= t))
        j = tpr - fpr
        if best is None or j > best[0]:
            best = (j, float(t), tpr, fpr)
    # AUC = P(anomaly score > normal score) + 0.5 * P(tie)
    greater = (anomaly[:, None] > normal[None, :]).mean()
    ties = (anomaly[:, None] == normal[None, :]).mean()
    auc = float(greater + 0.5 * ties)
    return best[1], auc, best[2], best[3]


def score_folder(folder, c3d, detector):
    from backend.inference import analyze_scores, predict_video

    results = {}
    for path in list_videos(folder):
        try:
            scores = predict_video(path, c3d, detector)
            smooth, _, _ = analyze_scores(scores)
            results[path] = float(np.max(smooth))
            print("scored {}: {:.4f}".format(os.path.basename(path), results[path]))
        except Exception as error:  # keep going on a bad file
            print("SKIPPED {}: {}".format(path, error), file=sys.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal", required=True, help="folder of normal videos")
    parser.add_argument("--anomaly", required=True, help="folder of anomalous videos")
    parser.add_argument("--out", help="optional JSON report path")
    args = parser.parse_args()

    from backend.inference import load_models

    c3d, detector = load_models()
    normal = score_folder(args.normal, c3d, detector)
    anomaly = score_folder(args.anomaly, c3d, detector)
    threshold, auc, tpr, fpr = choose_threshold(list(normal.values()), list(anomaly.values()))

    print("\nnormal videos: {}  anomalous videos: {}".format(len(normal), len(anomaly)))
    print("AUC: {:.3f}".format(auc))
    print("Best threshold (max smoothed score): {:.4f}".format(threshold))
    print("  true-positive rate: {:.3f}  false-positive rate: {:.3f}".format(tpr, fpr))
    if len(normal) < 20 or len(anomaly) < 20:
        print("WARNING: fewer than 20 videos in a class; treat this as indicative only.")

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(
                {"threshold": threshold, "auc": auc, "tpr": tpr, "fpr": fpr,
                 "normal": normal, "anomaly": anomaly},
                handle, indent=2,
            )


if __name__ == "__main__":
    main()
