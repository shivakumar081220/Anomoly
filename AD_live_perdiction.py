"""Command-line entry point for video anomaly inference."""

import argparse

from backend.inference import full_video_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run video anomaly detection")
    parser.add_argument("video", help="Path to a supported video file")
    parser.add_argument(
        "--output",
        help="Output MP4 path (defaults to a unique file in the system temp directory)",
    )
    arguments = parser.parse_args(argv)

    scores, threshold, is_anomaly, output_path = full_video_pipeline(
        arguments.video,
        output_video=arguments.output,
    )
    print("Anomaly detected: {}".format(is_anomaly))
    print("Threshold: {:.6f}".format(threshold))
    print("Segments scored: {}".format(len(scores)))
    print("Output video: {}".format(output_path))


if __name__ == "__main__":
    main()
