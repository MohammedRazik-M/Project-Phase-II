# Intent-GNN

Intent-GNN is a surveillance project for unattended-object analysis. The pipeline takes video, extracts tracked people and objects, converts those observations into a sequence JSON format, builds a spatio-temporal graph, and predicts unattended status and event risk.

This repository includes a small toy sequence for quick checks and the public ABODA video set for dataset-level experiments.

## What Is In The Repository

- `ABODA/`: public abandoned-object videos
- `sample_data/`: toy JSON sample used for smoke tests
- `src/intent_gnn/video_pipeline.py`: video ingestion, detection, and tracking
- `src/intent_gnn/video_to_sequence.py`: convert one video into project JSON
- `src/intent_gnn/run_video_pipeline.py`: convert one video and run inference
- `src/intent_gnn/aboda.py`: convert or evaluate all videos in the ABODA folder
- `src/intent_gnn/dataset.py`: load sequence JSON files
- `src/intent_gnn/graph_builder.py`: build the spatio-temporal graph
- `src/intent_gnn/model.py`: Intent-GNN model
- `src/intent_gnn/train.py`: training entrypoint
- `src/intent_gnn/infer.py`: inference entrypoint

## Environment

Use Python `3.10` to `3.13` for video processing. Some environments do not yet provide OpenCV wheels for Python `3.14`.

Install the project:

```bash
python -m pip install -e .
```

Optional but recommended:

```bash
python -m pip install ultralytics
```

If YOLO is not available, the preprocessing stage falls back to simple motion-based detection.

## Core Data Format

The graph pipeline works on sequence JSON files. Each file stores:

- frame index
- tracked people
- tracked objects
- optional labels
- optional zones

Example:

```json
{
  "camera_id": "cam_01",
  "fps": 10.0,
  "zones": [],
  "frames": [
    {
      "frame_index": 0,
      "people": [
        {
          "track_id": 1,
          "bbox": [0.12, 0.20, 0.20, 0.55],
          "confidence": 0.99,
          "embedding": [0.0, 0.0, 0.0, 0.0]
        }
      ],
      "objects": [
        {
          "track_id": 101,
          "bbox": [0.21, 0.48, 0.28, 0.58],
          "confidence": 0.98,
          "class_name": "bag"
        }
      ],
      "labels": {
        "unattended_object_ids": [],
        "owner_pairs": [],
        "risk_scores": {}
      }
    }
  ]
}
```

This JSON format is the interface between preprocessing and graph reasoning.

## Quick Start

Train on the toy sample:

```bash
python -m intent_gnn.train --data-dir sample_data --epochs 30 --checkpoint model.pt
```

Run inference on the toy sample:

```bash
python -m intent_gnn.infer --sequence sample_data/toy_sequence.json --checkpoint model.pt
```

Save inference output to disk:

```bash
python -m intent_gnn.infer --sequence sample_data/toy_sequence.json --checkpoint model.pt --output-json prediction.json
```

## Run The Pipeline On One Video

Convert a single video to sequence JSON:

```bash
python -m intent_gnn.video_to_sequence --video path/to/video.mp4 --output-json extracted_sequence.json
```

Common options:

```bash
python -m intent_gnn.video_to_sequence ^
  --video path/to/video.mp4 ^
  --output-json extracted_sequence.json ^
  --detector auto ^
  --yolo-model yolov8n.pt ^
  --frame-stride 3
```

Detector modes:

- `auto`
- `yolo`
- `motion`

Convert and run inference in one step:

```bash
python -m intent_gnn.run_video_pipeline ^
  --video path/to/video.mp4 ^
  --checkpoint model.pt ^
  --output-sequence generated_sequence.json ^
  --output-predictions video_predictions.json
```

## Run The Pipeline On ABODA

Convert all bundled ABODA videos into sequence JSON:

```bash
python -m intent_gnn.aboda convert --dataset-root ABODA --output-dir aboda_sequences
```

Convert all ABODA videos and run inference:

```bash
python -m intent_gnn.aboda infer ^
  --dataset-root ABODA ^
  --checkpoint model.pt ^
  --output-sequence-dir aboda_sequences ^
  --output-predictions aboda_predictions.json
```

The batch command scans the `ABODA/` folder for video files, exports one JSON sequence per video, runs inference on each sequence, and writes the combined results to a single JSON file.

## Zones

If you want to use semantic zones such as exits or waiting areas, keep them in a separate JSON file and pass them into the video preprocessing step. Each zone entry should include:

- `zone_id`
- `zone_type`
- `risk_bias`
- `polygon`

## Notes

- The quality of the full pipeline depends on the detector and tracker.
- YOLO gives better object-level results than the motion fallback.
- The video preprocessing stage produces unlabeled sequences by default, which is enough for inference.
- Training still requires labeled sequence JSON files with unattended-object and ownership targets.
