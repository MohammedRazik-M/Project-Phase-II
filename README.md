# Intent-GNN Video Surveillance Pipeline

1. Read raw CCTV video.
2. Detect and track people and objects.
3. Convert the video into the project sequence JSON format.
4. Build temporal interaction features and a spatio-temporal graph.
5. Run Intent-GNN to predict unattended-object status and risk.
6. Apply post-processing such as re-attendance suppression.

## End-to-End Flow

```text
Raw CCTV video
  -> video_to_sequence
  -> tracked sequence JSON
  -> graph_builder
  -> Intent-GNN model
  -> unattended probability / owner candidates / risk
```

## Project Structure

- `src/intent_gnn/video_pipeline.py`: raw-video detection, tracking, and sequence JSON export
- `src/intent_gnn/video_to_sequence.py`: CLI to convert a video into the project JSON format
- `src/intent_gnn/run_video_pipeline.py`: CLI to run raw video through the full pipeline
- `src/intent_gnn/dataset.py`: JSON sequence reader
- `src/intent_gnn/features.py`: temporal interaction features
- `src/intent_gnn/graph_builder.py`: spatio-temporal graph creation
- `src/intent_gnn/model.py`: edge-aware message passing network and prediction heads
- `src/intent_gnn/train.py`: training entrypoint
- `src/intent_gnn/infer.py`: sequence-JSON inference entrypoint
- `sample_data/toy_sequence.json`: example sequence format

## Installation

Base install:

```bash
python -m pip install -e .
```

Recommended Python version for raw-video support:

```text
Python 3.10 to 3.13
```

Optional detector for better video ingestion:

```bash
python -m pip install ultralytics
```

Notes:

- `opencv-python-headless` is now part of the base project because raw video ingestion depends on it.
- On Python 3.14, OpenCV wheels may be unavailable in some environments. If video ingestion installation fails, use Python 3.10 to 3.13.
- If `ultralytics` is installed, the video pipeline can use YOLO-based person and bag detection.
- If `ultralytics` is not installed, the pipeline falls back to motion-based detection using background subtraction.

## Input Sequence JSON Format

```json
{
  "camera_id": "cam_01",
  "fps": 10.0,
  "zones": [
    {
      "zone_id": "exit",
      "zone_type": "exit",
      "risk_bias": 0.9,
      "polygon": [[0.8, 0.0], [1.0, 0.0], [1.0, 1.0], [0.8, 1.0]]
    }
  ],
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

## Workflow 1: Train On Existing JSON Data

```bash
python -m intent_gnn.train --data-dir sample_data --epochs 30 --checkpoint model.pt
```

## Workflow 2: Infer On Existing JSON Data

```bash
python -m intent_gnn.infer --sequence sample_data/toy_sequence.json --checkpoint model.pt
```

You can also save the prediction:

```bash
python -m intent_gnn.infer --sequence sample_data/toy_sequence.json --checkpoint model.pt --output-json prediction.json
```

## Workflow 3: Convert Raw Video To Sequence JSON

```bash
python -m intent_gnn.video_to_sequence --video path/to/cctv.mp4 --output-json extracted_sequence.json
```

Useful options:

```bash
python -m intent_gnn.video_to_sequence ^
  --video path/to/cctv.mp4 ^
  --output-json extracted_sequence.json ^
  --zones-json zones.json ^
  --detector auto ^
  --yolo-model yolov8n.pt ^
  --frame-stride 3
```

Detector modes:

- `auto`: use YOLO if available, otherwise motion detection
- `yolo`: require Ultralytics YOLO
- `motion`: use background subtraction only

## Workflow 4: Run Raw Video End To End

```bash
python -m intent_gnn.run_video_pipeline ^
  --video path/to/cctv.mp4 ^
  --checkpoint model.pt ^
  --output-sequence generated_sequence.json ^
  --output-predictions video_predictions.json
```

This will:

1. read the video
2. detect and track entities
3. export the sequence JSON
4. run Intent-GNN on the generated sequence
5. print and save the final predictions

## Zone Configuration

You can pass optional zones in a separate JSON file:

```json
[
  {
    "zone_id": "exit",
    "zone_type": "exit",
    "risk_bias": 0.9,
    "polygon": [[0.8, 0.0], [1.0, 0.0], [1.0, 1.0], [0.8, 1.0]]
  },
  {
    "zone_id": "waiting",
    "zone_type": "waiting",
    "risk_bias": 0.2,
    "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 1.0], [0.0, 1.0]]
  }
]
```

## Practical Notes

- The best raw-video results come from installing `ultralytics` so the pipeline can detect `person`, `backpack`, `handbag`, and `suitcase`.
- The motion fallback is useful for demonstrating the pipeline on generic CCTV footage, but it is less semantically accurate than YOLO.
- The sequence JSON generated from video is unlabeled by default, which is fine for inference.
- For training, you still need labeled JSON sequences with unattended labels, owner pairs, and optional risk scores.

## Current Architecture Philosophy

- Keep the JSON format as the project contract between preprocessing and graph reasoning.
- Allow multiple front ends to produce that JSON:
  - manual annotation
  - tracker export
  - raw CCTV video preprocessing
- Keep Intent-GNN independent from any one detector or tracker.
