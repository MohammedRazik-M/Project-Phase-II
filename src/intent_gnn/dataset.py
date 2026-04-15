import json
from pathlib import Path
from typing import Iterable, List

from torch.utils.data import Dataset

from .config import GraphConfig
from .graph_builder import IntentGraphBuilder
from .schemas import Detection, FrameLabels, FrameRecord, OwnerPairLabel, SequenceRecord, Zone


def _parse_detection(raw: dict) -> Detection:
    return Detection(
        track_id=int(raw["track_id"]),
        bbox=tuple(float(v) for v in raw["bbox"]),
        confidence=float(raw.get("confidence", 1.0)),
        embedding=raw.get("embedding"),
        class_name=raw.get("class_name", ""),
    )


def _parse_sequence(path: Path) -> SequenceRecord:
    data = json.loads(path.read_text(encoding="utf-8"))
    zones = [
        Zone(
            zone_id=str(zone["zone_id"]),
            zone_type=str(zone["zone_type"]),
            risk_bias=float(zone.get("risk_bias", 0.0)),
            polygon=[tuple(float(v) for v in point) for point in zone["polygon"]],
        )
        for zone in data.get("zones", [])
    ]
    frames: List[FrameRecord] = []
    for frame in data["frames"]:
        labels_raw = frame.get("labels", {})
        labels = FrameLabels(
            unattended_object_ids=[int(v) for v in labels_raw.get("unattended_object_ids", [])],
            owner_pairs=[
                OwnerPairLabel(
                    person_track_id=int(pair["person_track_id"]),
                    object_track_id=int(pair["object_track_id"]),
                )
                for pair in labels_raw.get("owner_pairs", [])
            ],
            risk_scores={str(k): float(v) for k, v in labels_raw.get("risk_scores", {}).items()},
        )
        frames.append(
            FrameRecord(
                frame_index=int(frame["frame_index"]),
                people=[_parse_detection(det) for det in frame.get("people", [])],
                objects=[_parse_detection(det) for det in frame.get("objects", [])],
                labels=labels,
            )
        )
    return SequenceRecord(
        camera_id=str(data.get("camera_id", path.stem)),
        fps=float(data.get("fps", 10.0)),
        zones=zones,
        frames=frames,
    )


class IntentGraphDataset(Dataset):
    def __init__(self, data_dir: str, graph_config: GraphConfig):
        self.builder = IntentGraphBuilder(graph_config)
        self.samples = []
        for path in sorted(Path(data_dir).glob("*.json")):
            sequence = _parse_sequence(path)
            self.samples.extend(self.builder.build_samples(sequence))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def identity_collate(batch: Iterable):
    return list(batch)
