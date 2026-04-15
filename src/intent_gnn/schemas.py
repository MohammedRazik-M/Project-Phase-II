from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch


BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    track_id: int
    bbox: BBox
    confidence: float
    embedding: Optional[Sequence[float]] = None
    class_name: str = ""

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def size(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (max(x2 - x1, 1e-6), max(y2 - y1, 1e-6))

    @property
    def area(self) -> float:
        w, h = self.size
        return w * h


@dataclass
class OwnerPairLabel:
    person_track_id: int
    object_track_id: int


@dataclass
class FrameLabels:
    unattended_object_ids: List[int] = field(default_factory=list)
    owner_pairs: List[OwnerPairLabel] = field(default_factory=list)
    risk_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class Zone:
    zone_id: str
    zone_type: str
    risk_bias: float
    polygon: Sequence[Tuple[float, float]]

    @property
    def centroid(self) -> Tuple[float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (sum(xs) / len(xs), sum(ys) / len(ys))


@dataclass
class FrameRecord:
    frame_index: int
    people: List[Detection]
    objects: List[Detection]
    labels: FrameLabels


@dataclass
class SequenceRecord:
    camera_id: str
    fps: float
    zones: List[Zone]
    frames: List[FrameRecord]


@dataclass
class GraphBatch:
    node_features: torch.Tensor
    node_types: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    object_node_indices: torch.Tensor
    owner_pair_indices: torch.Tensor
    owner_pair_edge_features: torch.Tensor
    risk_zone_features: torch.Tensor
    unattended_targets: torch.Tensor
    owner_targets: torch.Tensor
    risk_targets: torch.Tensor
    object_track_ids: List[int]
    person_track_ids: List[int]
    metadata: Dict[str, object] = field(default_factory=dict)
