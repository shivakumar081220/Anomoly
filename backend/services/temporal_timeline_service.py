"""Validate source-to-parent timing without inferring offsets from filenames."""

import math
import json
import re


VERIFIED_PARENT_TIMELINE = "VERIFIED_PARENT_TIMELINE"
SEGMENT_RELATIVE_ONLY = "SEGMENT_RELATIVE_ONLY"
PARENT_TIMELINE_UNAVAILABLE = "PARENT_TIMELINE_UNAVAILABLE"
TIMING_METADATA_INVALID = "TIMING_METADATA_INVALID"
TIMING_STATUSES = {
    VERIFIED_PARENT_TIMELINE,
    SEGMENT_RELATIVE_ONLY,
    PARENT_TIMELINE_UNAVAILABLE,
    TIMING_METADATA_INVALID,
}


def apply_timing_metadata(
    segments,
    expected_segment_count=32,
    parent_timing_metadata=None,
):
    records = [dict(segment) for segment in segments] if isinstance(segments, list) else []
    result = {
        "timing_status": PARENT_TIMELINE_UNAVAILABLE,
        "parent_duration_seconds": None,
        "timing_provenance": "PARENT_TIMELINE_UNAVAILABLE",
        "mapping_confidence_status": PARENT_TIMELINE_UNAVAILABLE,
        "segments": records,
        "timing_errors": [],
    }

    error = _validate_segment_records(records, expected_segment_count)
    if not error and {record.get("time_basis") for record in records} == {
        "unavailable_aggregate"
    }:
        for record in records:
            record.update(
                {
                    "segment_start_seconds": None,
                    "segment_end_seconds": None,
                    "parent_start_seconds": None,
                    "parent_end_seconds": None,
                    "source_duration_seconds": None,
                    "timing_status": PARENT_TIMELINE_UNAVAILABLE,
                    "timing_provenance": "aggregate_scores_without_source_mapping",
                }
            )
        result["timing_provenance"] = "aggregate_scores_without_source_mapping"
        result["timing_errors"] = ["PARENT_TIMELINE_UNAVAILABLE"]
        return result
    if error:
        return _mark_invalid(result, error)

    time_bases = {record.get("time_basis") for record in records}
    if time_bases == {"source_video"}:
        timing = _validate_source_video_segments(records)
        if timing["error"]:
            return _mark_invalid(result, timing["error"])
        result.update(
            {
                "timing_status": VERIFIED_PARENT_TIMELINE,
                "parent_duration_seconds": timing["duration"],
                "timing_provenance": "validated_source_video_frame_indices_and_fps",
                "mapping_confidence_status": VERIFIED_PARENT_TIMELINE,
                "timing_errors": [],
            }
        )
        for record in records:
            record.update(
                {
                    "segment_start_seconds": 0.0,
                    "segment_end_seconds": float(
                        record["source_frame_count"] / record["source_fps"]
                    ),
                    "parent_start_seconds": float(record["start_seconds"]),
                    "parent_end_seconds": float(record["end_seconds"]),
                    "source_duration_seconds": float(
                        record["source_frame_count"] / record["source_fps"]
                    ),
                    "timing_status": VERIFIED_PARENT_TIMELINE,
                    "timing_provenance": result["timing_provenance"],
                }
            )
        return result

    if time_bases != {"segment_relative"}:
        return _mark_invalid(
            result,
            "Segment records mix or omit supported time bases.",
        )

    for record in records:
        record.update(
            {
                "segment_start_seconds": float(record["start_seconds"]),
                "segment_end_seconds": float(record["end_seconds"]),
                "parent_start_seconds": None,
                "parent_end_seconds": None,
                "source_duration_seconds": float(
                    record["source_frame_count"] / record["source_fps"]
                ),
                "timing_status": SEGMENT_RELATIVE_ONLY,
                "timing_provenance": "source_segment_metadata",
            }
        )

    if parent_timing_metadata is None:
        result["timing_errors"] = ["PARENT_TIMELINE_UNAVAILABLE"]
        return result

    timing, error = _validate_authoritative_parent_offsets(
        records,
        parent_timing_metadata,
    )
    if error:
        result["timing_status"] = TIMING_METADATA_INVALID
        result["mapping_confidence_status"] = TIMING_METADATA_INVALID
        result["timing_provenance"] = "invalid_parent_timing_metadata"
        result["timing_errors"] = [error]
        return result

    result.update(
        {
            "timing_status": VERIFIED_PARENT_TIMELINE,
            "parent_duration_seconds": timing["parent_duration_seconds"],
            "timing_provenance": timing["provenance"],
            "mapping_confidence_status": VERIFIED_PARENT_TIMELINE,
            "timing_errors": [],
        }
    )
    offsets_by_index = {
        item["segment_index"]: item for item in timing["offsets"]
    }
    for record in records:
        offset = offsets_by_index[record["segment_index"]]
        record.update(
            {
                "parent_start_seconds": offset["start_seconds"],
                "parent_end_seconds": offset["end_seconds"],
                "timing_status": VERIFIED_PARENT_TIMELINE,
                "timing_provenance": timing["provenance"],
            }
        )
    return result


def validate_temporal_analysis(temporal_analysis):
    if not isinstance(temporal_analysis, dict):
        raise ValueError("Temporal analysis must be an object")
    timing_status = temporal_analysis.get("timing_status")
    if timing_status not in TIMING_STATUSES:
        raise ValueError("Temporal analysis has an invalid timing status")
    segments = temporal_analysis.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Temporal analysis segments must be a list")
    parent_duration = temporal_analysis.get("parent_duration_seconds")
    if timing_status == VERIFIED_PARENT_TIMELINE:
        if not _is_finite_positive(parent_duration):
            raise ValueError("Verified parent timeline has an invalid duration")
    elif parent_duration is not None:
        raise ValueError("Unverified parent duration must be null")

    for expected_index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError("Temporal segment record is malformed")
        index = segment.get("segment_index")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index != expected_index
        ):
            raise ValueError("Temporal segment indices are missing or out of order")
        if not isinstance(segment.get("source_file"), str) or not segment["source_file"]:
            raise ValueError("Temporal segment source filename is missing")
        if segment.get("timing_status") not in TIMING_STATUSES:
            raise ValueError("Temporal segment has an invalid timing status")

        score = segment.get("anomaly_score")
        threshold = segment.get("configured_threshold")
        if score is not None and (
            not _is_finite_nonnegative(score)
            or score > 1
            or not _is_finite_nonnegative(threshold)
            or threshold > 1
        ):
            raise ValueError("Temporal segment score or threshold is invalid")
        if score is not None:
            prediction = "abnormal" if score >= threshold else "normal"
            if segment.get("prediction") != prediction:
                raise ValueError("Temporal segment prediction does not match its score")

        parent_start = segment.get("parent_start_seconds")
        parent_end = segment.get("parent_end_seconds")
        segment_start = segment.get("segment_start_seconds")
        segment_end = segment.get("segment_end_seconds")
        if segment.get("status") == "success":
            fps = segment.get("source_fps")
            frame_count = segment.get("source_frame_count")
            if (
                not _is_finite_positive(fps)
                or isinstance(frame_count, bool)
                or not isinstance(frame_count, int)
                or frame_count <= 0
                or not _is_finite_nonnegative(segment_start)
                or not _is_finite_positive(segment_end)
                or not math.isclose(segment_start, 0.0, abs_tol=1e-6)
                or not math.isclose(
                    segment_end,
                    frame_count / fps,
                    rel_tol=0.0,
                    abs_tol=1e-4,
                )
            ):
                raise ValueError("Segment-relative timestamps are invalid")
        if timing_status == VERIFIED_PARENT_TIMELINE:
            if (
                segment.get("timing_status") != VERIFIED_PARENT_TIMELINE
                or not _is_finite_nonnegative(parent_start)
                or not _is_finite_positive(parent_end)
                or parent_end <= parent_start
                or parent_end > parent_duration + 1e-6
            ):
                raise ValueError("Verified parent segment timestamps are invalid")
        elif parent_start is not None or parent_end is not None:
            raise ValueError("Unverified parent segment timestamps must be null")

        frames = segment.get("evidence_frames", [])
        if not isinstance(frames, list):
            raise ValueError("Segment evidence frames must be a list")
        for frame in frames:
            if not isinstance(frame, dict):
                raise ValueError("A segment evidence frame record is malformed")
            filename = frame.get("filename")
            if (
                not isinstance(filename, str)
                or not re.fullmatch(
                    r"segment-{:02d}-(?:beginning|middle|ending)\.jpg".format(index),
                    filename,
                )
                or frame.get("segment_index") != index
                or frame.get("source_filename") != segment["source_file"]
            ):
                raise ValueError("Evidence frame is associated with the wrong source segment")
            frame_index = frame.get("frame_index")
            relative_time = frame.get("segment_relative_timestamp_seconds")
            if (
                isinstance(frame_index, bool)
                or not isinstance(frame_index, int)
                or frame_index < 0
                or not _is_finite_nonnegative(relative_time)
            ):
                raise ValueError("Evidence frame index or timestamp is invalid")
            fps = segment.get("source_fps")
            frame_count = segment.get("source_frame_count")
            if (
                not _is_finite_positive(fps)
                or isinstance(frame_count, bool)
                or not isinstance(frame_count, int)
                or frame_count <= 0
            ):
                raise ValueError("Evidence source FPS or frame count is invalid")
            if segment.get("time_basis") == "source_video":
                frame_start = segment.get("source_frame_start")
                frame_end = segment.get("source_frame_end_exclusive")
                if (
                    isinstance(frame_start, bool)
                    or isinstance(frame_end, bool)
                    or not isinstance(frame_start, int)
                    or not isinstance(frame_end, int)
                    or not frame_start <= frame_index < frame_end
                    or not math.isclose(
                        relative_time,
                        (frame_index - frame_start) / fps,
                        rel_tol=0.0,
                        abs_tol=1e-5,
                    )
                ):
                    raise ValueError("Evidence frame does not belong to its source window")
            elif (
                segment.get("time_basis") != "segment_relative"
                or frame_index >= frame_count
                or not math.isclose(
                    relative_time,
                    frame_index / fps,
                    rel_tol=0.0,
                    abs_tol=1e-5,
                )
            ):
                raise ValueError("Evidence frame does not belong to its source segment")
            if score is not None and (
                not _is_finite_nonnegative(frame.get("anomaly_score"))
                or not _is_finite_nonnegative(
                    frame.get("configured_threshold")
                )
                or not math.isclose(
                    frame.get("anomaly_score", float("nan")),
                    score,
                    rel_tol=0.0,
                    abs_tol=1e-7,
                )
                or not math.isclose(
                    frame.get("configured_threshold", float("nan")),
                    threshold,
                    rel_tol=0.0,
                    abs_tol=1e-7,
                )
            ):
                raise ValueError("Evidence frame score or threshold does not match its segment")
            frame_parent_time = frame.get("parent_timestamp_seconds")
            if timing_status == VERIFIED_PARENT_TIMELINE:
                if (
                    not _is_finite_nonnegative(frame_parent_time)
                    or frame_parent_time > parent_duration
                    or frame.get("timing_status") != VERIFIED_PARENT_TIMELINE
                    or not math.isclose(
                        frame_parent_time,
                        frame_index / fps
                        if segment.get("time_basis") == "source_video"
                        else parent_start + relative_time,
                        rel_tol=0.0,
                        abs_tol=1e-5,
                    )
                ):
                    raise ValueError("Verified evidence parent timestamp is invalid")
            elif frame_parent_time is not None:
                raise ValueError("Unverified evidence parent timestamp must be null")

    try:
        json.dumps(temporal_analysis, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Temporal analysis is not strict-JSON serializable") from error
    return True


def _validate_segment_records(records, expected_segment_count):
    if (
        isinstance(expected_segment_count, bool)
        or not isinstance(expected_segment_count, int)
        or expected_segment_count <= 0
    ):
        return "Expected segment count must be a positive integer."
    if len(records) != expected_segment_count:
        return "Expected {} segment records; received {}.".format(
            expected_segment_count,
            len(records),
        )

    for expected_index, record in enumerate(records):
        index = record.get("segment_index")
        if isinstance(index, bool) or not isinstance(index, int):
            return "Segment index at position {} is invalid.".format(expected_index)
        if index != expected_index:
            return "Missing, duplicate, or out-of-order segment index at position {}.".format(
                expected_index
            )
        if record.get("time_basis") == "unavailable_aggregate":
            if record.get("status") != "aggregate":
                return "Aggregate score record status is invalid."
            continue
        if record.get("status") != "success":
            return "Source segment {} is missing, unreadable, or failed processing.".format(
                index
            )
        score = record.get("anomaly_score")
        threshold = record.get("configured_threshold")
        if (
            not _is_finite_nonnegative(score)
            or score > 1
            or not _is_finite_nonnegative(threshold)
            or threshold > 1
        ):
            return "Anomaly score or threshold is invalid for segment {}.".format(
                index
            )
        expected_prediction = "abnormal" if score >= threshold else "normal"
        if record.get("prediction") != expected_prediction:
            return "Segment prediction does not match score and threshold at index {}.".format(
                index
            )
        if not isinstance(record.get("source_file"), str) or not record["source_file"]:
            return "Source filename is missing for segment {}.".format(index)
        if not _is_finite_positive(record.get("source_fps")):
            return "FPS is invalid for segment {}.".format(index)
        frame_count = record.get("source_frame_count")
        if (
            isinstance(frame_count, bool)
            or not isinstance(frame_count, int)
            or frame_count <= 0
        ):
            return "Frame count is invalid for segment {}.".format(index)
        start = record.get("start_seconds")
        end = record.get("end_seconds")
        if not _is_finite_nonnegative(start) or not _is_finite_positive(end):
            return "Segment-relative time range is invalid for segment {}.".format(
                index
            )
        duration = frame_count / float(record["source_fps"])
        if (
            start > end
            or (
                record.get("time_basis") == "segment_relative"
                and not math.isclose(start, 0.0, abs_tol=1e-6)
            )
            or not math.isclose(end - start, duration, rel_tol=0.0, abs_tol=1e-4)
        ):
            return "Segment-relative duration conflicts with frame count/FPS for segment {}.".format(
                index
            )
    return None


def _validate_source_video_segments(records):
    source_files = {record["source_file"] for record in records}
    fps_values = [float(record["source_fps"]) for record in records]
    if len(source_files) != 1:
        return {"error": "Source-video windows refer to multiple source files."}
    if any(not math.isclose(fps, fps_values[0], rel_tol=0.0, abs_tol=1e-6) for fps in fps_values):
        return {"error": "Source-video frame windows report inconsistent FPS."}

    previous_end = 0
    for record in records:
        start = record.get("source_frame_start")
        end = record.get("source_frame_end_exclusive")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start != previous_end
            or end <= start
            or end - start != record["source_frame_count"]
        ):
            return {"error": "Source-video frame ranges have a gap, overlap, or invalid length."}
        fps = float(record["source_fps"])
        if (
            not math.isclose(
                float(record["start_seconds"]),
                start / fps,
                rel_tol=0.0,
                abs_tol=1e-5,
            )
            or not math.isclose(
                float(record["end_seconds"]),
                end / fps,
                rel_tol=0.0,
                abs_tol=1e-5,
            )
        ):
            return {"error": "Source-video timestamps do not match frame indices and FPS."}
        previous_end = end
    duration = previous_end / fps_values[0]
    return {"duration": duration, "error": None}


def _validate_authoritative_parent_offsets(records, metadata):
    if not isinstance(metadata, dict):
        return None, "Parent timing metadata must be an object."
    if metadata.get("verification_status") != "independently_verified":
        return None, "Parent timing offsets have not been independently verified."
    provenance = metadata.get("provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        return None, "Parent timing metadata has no provenance reference."
    parent_duration = metadata.get("parent_duration_seconds")
    if not _is_finite_positive(parent_duration):
        return None, "Parent duration is missing or invalid."
    offsets = metadata.get("offsets")
    if not isinstance(offsets, list) or len(offsets) != len(records):
        return None, "Parent offsets are missing or incomplete."

    by_index = {}
    for offset in offsets:
        if not isinstance(offset, dict):
            return None, "A parent offset record is malformed."
        index = offset.get("segment_index")
        start = offset.get("start_seconds")
        end = offset.get("end_seconds")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index in by_index
            or not _is_finite_nonnegative(start)
            or not _is_finite_positive(end)
            or end <= start
            or end > parent_duration
        ):
            return None, "Parent offsets contain invalid, duplicate, or out-of-range values."
        by_index[index] = {
            "segment_index": index,
            "start_seconds": float(start),
            "end_seconds": float(end),
        }
    if set(by_index) != set(range(len(records))):
        return None, "Parent offsets omit or add segment indices."

    ordered = [by_index[index] for index in range(len(records))]
    for index, (record, offset) in enumerate(zip(records, ordered)):
        relative_duration = float(record["source_duration_seconds"])
        parent_duration_for_segment = (
            offset["end_seconds"] - offset["start_seconds"]
        )
        frame_tolerance = 1.0 / float(record["source_fps"])
        if abs(parent_duration_for_segment - relative_duration) > max(
            frame_tolerance,
            1e-4,
        ):
            return None, "Parent offset duration conflicts with source duration at segment {}.".format(
                index
            )
        if index and not math.isclose(
            offset["start_seconds"],
            ordered[index - 1]["end_seconds"],
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            return None, "Parent offsets contain a gap or overlap."
    return {
        "provenance": provenance.strip(),
        "parent_duration_seconds": float(parent_duration),
        "offsets": ordered,
    }, None


def _is_finite_positive(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def _is_finite_nonnegative(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _mark_invalid(result, error):
    result.update(
        {
            "timing_status": TIMING_METADATA_INVALID,
            "mapping_confidence_status": TIMING_METADATA_INVALID,
            "timing_provenance": "invalid_source_or_parent_timing_metadata",
            "timing_errors": [error],
        }
    )
    for record in result["segments"]:
        if (
            record.get("time_basis") == "source_video"
            and _is_finite_positive(record.get("source_fps"))
            and isinstance(record.get("source_frame_count"), int)
            and not isinstance(record.get("source_frame_count"), bool)
            and record["source_frame_count"] > 0
        ):
            segment_start = 0.0
            segment_end = (
                record["source_frame_count"] / record["source_fps"]
            )
        elif record.get("time_basis") == "segment_relative":
            segment_start = record.get("start_seconds")
            segment_end = record.get("end_seconds")
        else:
            segment_start = None
            segment_end = None
        record.update(
            {
                "segment_start_seconds": segment_start,
                "segment_end_seconds": segment_end,
                "parent_start_seconds": None,
                "parent_end_seconds": None,
                "timing_status": TIMING_METADATA_INVALID,
                "timing_provenance": result["timing_provenance"],
            }
        )
    return result
