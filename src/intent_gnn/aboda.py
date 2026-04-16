import argparse
import json
from pathlib import Path
from typing import Dict, List

from .infer import predict_sequence_file
from .video_pipeline import VideoSequenceBuilder


def discover_aboda_videos(dataset_root: str) -> List[Path]:
    root = Path(dataset_root)
    return sorted(
        [path for path in root.iterdir() if path.is_file() and path.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}]
    )


def convert_aboda_dataset(
    dataset_root: str,
    output_dir: str,
    detector: str = "auto",
    yolo_model: str = "yolov8n.pt",
    frame_stride: int = 3,
) -> List[Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    builder = VideoSequenceBuilder(
        detector=detector,
        yolo_model_name=yolo_model,
        frame_stride=frame_stride,
    )
    generated: List[Path] = []
    for video_path in discover_aboda_videos(dataset_root):
        output_path = output_root / f"{video_path.stem}.json"
        builder.build_sequence(str(video_path), str(output_path))
        generated.append(output_path)
    return generated


def run_aboda_inference(
    dataset_root: str,
    checkpoint_path: str,
    output_sequence_dir: str,
    output_prediction_path: str,
    detector: str = "auto",
    yolo_model: str = "yolov8n.pt",
    frame_stride: int = 3,
) -> List[Dict[str, object]]:
    sequence_paths = convert_aboda_dataset(
        dataset_root=dataset_root,
        output_dir=output_sequence_dir,
        detector=detector,
        yolo_model=yolo_model,
        frame_stride=frame_stride,
    )
    results: List[Dict[str, object]] = []
    for sequence_path in sequence_paths:
        predictions = predict_sequence_file(str(sequence_path), checkpoint_path)
        results.append({"sequence_file": sequence_path.name, "predictions": predictions})
    Path(output_prediction_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert_parser = subparsers.add_parser("convert", help="Convert all ABODA videos into project JSON sequences")
    convert_parser.add_argument("--dataset-root", required=True)
    convert_parser.add_argument("--output-dir", required=True)
    convert_parser.add_argument("--detector", choices=["auto", "yolo", "motion"], default="auto")
    convert_parser.add_argument("--yolo-model", default="yolov8n.pt")
    convert_parser.add_argument("--frame-stride", type=int, default=3)

    infer_parser = subparsers.add_parser("infer", help="Convert ABODA videos and run inference on all generated sequences")
    infer_parser.add_argument("--dataset-root", required=True)
    infer_parser.add_argument("--checkpoint", required=True)
    infer_parser.add_argument("--output-sequence-dir", required=True)
    infer_parser.add_argument("--output-predictions", required=True)
    infer_parser.add_argument("--detector", choices=["auto", "yolo", "motion"], default="auto")
    infer_parser.add_argument("--yolo-model", default="yolov8n.pt")
    infer_parser.add_argument("--frame-stride", type=int, default=3)

    args = parser.parse_args()

    if args.command == "convert":
        outputs = convert_aboda_dataset(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            detector=args.detector,
            yolo_model=args.yolo_model,
            frame_stride=args.frame_stride,
        )
        print(f"Generated {len(outputs)} sequence files")
        for path in outputs:
            print(path)
        return

    results = run_aboda_inference(
        dataset_root=args.dataset_root,
        checkpoint_path=args.checkpoint,
        output_sequence_dir=args.output_sequence_dir,
        output_prediction_path=args.output_predictions,
        detector=args.detector,
        yolo_model=args.yolo_model,
        frame_stride=args.frame_stride,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
