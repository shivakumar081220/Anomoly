def build_suspicious_intervals(scores, threshold, duration, is_anomaly):
    if not is_anomaly or len(scores) == 0:
        return []

    intervals = []
    start_index = None
    for index, score in enumerate(scores):
        above_threshold = score >= threshold
        if above_threshold and start_index is None:
            start_index = index
        if start_index is not None and (not above_threshold or index == len(scores) - 1):
            end_index = index if above_threshold else index - 1
            start_seconds = start_index * duration / len(scores)
            end_seconds = (end_index + 1) * duration / len(scores)
            intervals.append(
                {
                    "start_seconds": round(start_seconds, 3),
                    "end_seconds": round(end_seconds, 3),
                    "start_label": _format_time(start_seconds),
                    "end_label": _format_time(end_seconds),
                    "maximum_score": round(max(scores[start_index:end_index + 1]), 6),
                }
            )
            start_index = None
    return intervals


def build_result(scores, threshold, is_anomaly, duration, processing_seconds):
    score_values = [float(score) for score in scores]
    return {
        "is_anomaly": bool(is_anomaly),
        "status": "abnormal" if is_anomaly else "normal",
        "anomaly_score": max(score_values),
        "threshold": float(threshold),
        "scores": score_values,
        "duration": float(duration),
        "processing_seconds": round(float(processing_seconds), 3),
        "alarm_triggered": bool(is_anomaly),
        "suspicious_intervals": build_suspicious_intervals(
            score_values,
            float(threshold),
            float(duration),
            bool(is_anomaly),
        ),
    }


def _format_time(seconds):
    total_seconds = int(seconds)
    return "{:02d}:{:02d}".format(total_seconds // 60, total_seconds % 60)
