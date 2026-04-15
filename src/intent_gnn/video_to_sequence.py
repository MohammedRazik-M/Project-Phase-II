import argparse

from .video_pipeline import VideoSequenceBuilder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to the input video")
    parser.add_argument("--output-json", required=True, help="Path to the output sequence JSON")
    parser.add_argument("--zones-json", default=None, help="Optional zone configuration JSON")
    parser.add_argument("--detector", choices=["auto", "yolo", "motion"], default="auto")
    parser.add_argument("--yolo-model", default="yolov8n.pt")
    parser.add_argument("--frame-stride", type=int, default=3)
    args = parser.parse_args()

    builder = VideoSequenceBuilder(
        detector=args.detector,
        yolo_model_name=args.yolo_model,
        frame_stride=args.frame_stride,
    )
    sequence = builder.build_sequence(args.video, args.output_json, zones_path=args.zones_json)
    print(f"Saved {len(sequence['frames'])} processed frames to {args.output_json}")


if __name__ == "__main__":
    main()
