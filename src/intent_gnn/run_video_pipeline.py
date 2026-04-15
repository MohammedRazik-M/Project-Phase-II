import argparse
import json
from pathlib import Path

from .infer import predict_sequence_file
from .video_pipeline import VideoSequenceBuilder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to the input CCTV video")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained Intent-GNN checkpoint")
    parser.add_argument("--output-sequence", default="generated_sequence.json", help="Where to save the extracted sequence JSON")
    parser.add_argument("--output-predictions", default="video_predictions.json", help="Where to save the final prediction JSON")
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
    builder.build_sequence(args.video, args.output_sequence, zones_path=args.zones_json)

    predictions = predict_sequence_file(args.output_sequence, args.checkpoint)
    Path(args.output_predictions).write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
