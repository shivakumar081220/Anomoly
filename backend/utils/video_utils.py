from backend.inference import validate_video


def inspect_video(video_path, max_size_bytes):
    return validate_video(video_path, max_size_bytes=max_size_bytes)
